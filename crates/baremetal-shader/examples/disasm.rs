//! Disassembles a dumped code piece: `BAREMETAL_PIECE=<file> [BAREMETAL_WAVE32=1] cargo run --example disasm`;
//! `BAREMETAL_CONTAINER=<file>` takes the code of a guessed graphics container (`FSPG` part) or of
//! a compute container (`FSPX` part, at its own wave size) instead,
//! or of a title container's programs (as `BAREMETAL_DUMP_REFUSED` writes them; the patched code,
//! each program under a line with its stage, wave size and threads);
//! `BAREMETAL_SHADER=<file>` the first program in a dumped shader's `DXIL` part (a sweep corpus file).
//! `BAREMETAL_LAYOUT=1` with `BAREMETAL_CONTAINER` names each root parameter and tags every scalar
//! memory read with the root parameter (and its offset) whose SGPRs hold the address.

fn main() {
    let mut wave64 = std::env::var_os("BAREMETAL_WAVE32").is_none();
    let mut tagged: Option<baremetal_shader::native::NativeProgram> = None;
    let code = if let Ok(path) = std::env::var("BAREMETAL_SHADER") {
        let bytes = std::fs::read(path).expect("readable shader");
        let c = baremetal_shader::Container::parse(&bytes).expect("a container");
        let part = c.part(baremetal_shader::FourCC::DXIL).expect("a DXIL part");
        baremetal_shader::native_programs(part.data).expect("native programs")[0].patched_code()
    } else if let Ok(path) = std::env::var("BAREMETAL_CONTAINER") {
        let bytes = std::fs::read(path).expect("readable container");
        let c = baremetal_shader::Container::parse(&bytes).expect("a container");
        if let Some(dxil) = c.part(baremetal_shader::FourCC::DXIL) {
            for p in baremetal_shader::native_programs(dxil.data).expect("native programs") {
                println!("; {:?} wave64={} vgprs={} io={:?}", p.stage, p.wave64, p.vgprs, p.io);
                match baremetal_shader::gfx10::decode(&p.patched_code()) {
                    Ok(list) => list.iter().for_each(|i| {
                        let words: Vec<String> = i.words.iter().map(|w| format!("{w:08x}")).collect();
                        println!("{:04x}: {:<60} ; {}", i.offset, i.text(p.wave64), words.join(" "))
                    }),
                    Err(e) => println!("decode failed: {e}"),
                }
            }
            return;
        }
        let part = c.part(baremetal_shader::FourCC::ACCC).expect("an ACCC part");
        if part.data.starts_with(b"FSPX") {
            let p = baremetal_shader::native_programs(part.data).expect("an FSPX program").remove(0);
            wave64 = p.wave64;
            if std::env::var_os("BAREMETAL_LAYOUT").is_some() {
                for (i, e) in p.layout.iter().enumerate() {
                    println!(
                        "; param {i} slot={} root={:?} sgprs={} user_data={} first_sgpr={}",
                        e.slot, e.root, e.sgprs, e.user_data, p.stage.user_sgpr(e.user_data)
                    );
                }
            }
            let code = p.code.clone();
            tagged = Some(p);
            code
        } else {
            let word = |at: usize| u32::from_le_bytes(part.data[at..at + 4].try_into().unwrap()) as usize;
            part.data[16..16 + word(8)].to_vec()
        }
    } else {
        let path = std::env::var("BAREMETAL_PIECE").expect("BAREMETAL_PIECE names a dumped code piece");
        std::fs::read(path).expect("readable piece")
    };
    match baremetal_shader::gfx10::decode(&code) {
        Ok(list) => {
            for i in list {
                let mut tag = String::new();
                if let Some(p) = &tagged
                    && let baremetal_shader::gfx10::Fields::Smem {
                        base: baremetal_shader::gfx10::Operand::Scalar { code, .. },
                        offset,
                        ..
                    } = &i.fields(wave64)
                    && let Some((pi, e)) = p.layout.iter().enumerate().find(|(_, e)| {
                        let first = u32::from(p.stage.user_sgpr(e.user_data));
                        u32::from(*code) >= first && u32::from(*code) < first + e.sgprs
                    })
                {
                    tag = format!("   ; param {pi} {:?} {}", e.root, offset);
                }
                println!("{:04x}: {}{}", i.offset, i.text(wave64), tag);
            }
        }
        Err(e) => println!("decode failed: {e}"),
    }
}

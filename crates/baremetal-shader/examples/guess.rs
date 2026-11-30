//! Translates a dumped graphics piece pair as the guessed path does:
//! `BAREMETAL_CODE=<code> BAREMETAL_META=<metadata> BAREMETAL_STAGE=vs|ps cargo run --example guess`.

fn main() {
    let read = |s: baremetal_core::switches::Switch| std::fs::read(s.var().unwrap_or_else(|_| panic!("{} is not set", s.name))).expect("readable piece");
    let stage = match baremetal_core::switches::STAGE.var().as_deref() {
        Ok("ps") => baremetal_shader::HwStage::Ps,
        _ => baremetal_shader::HwStage::Vs,
    };
    let c = if baremetal_core::switches::CONTAINER.is_set() {
        read(baremetal_core::switches::CONTAINER)
    } else {
        baremetal_shader::emit::graphics::container(stage, &read(baremetal_core::switches::CODE), &read(baremetal_core::switches::META)).expect("container")
    };
    let options = baremetal_shader::emit::Options { wave32_host: true, zero_copy_memory: true, rect_list: baremetal_core::switches::RECT.on(), ..Default::default() };
    match baremetal_shader::emit::translate_with(&c, options) {
        Ok(h) => {
            println!("{:?} dxil {} bytes", h.stage, h.dxil.len());
            println!("user_data {:?}", h.user_data);
            println!("table_entries {:?}", h.table_entries);
            println!("cbvs {:?} srvs {:?} uavs {:?} memory {} heap {} view_addresses {}", h.root_cbvs, h.root_srvs, h.root_uavs, h.memory, h.heap, h.view_addresses);
            if let Ok(p) = baremetal_core::switches::DXIL.var() {
                std::fs::write(p, &h.dxil).expect("writable");
            }
        }
        Err(e) => println!("translation failed: {e}"),
    }
}

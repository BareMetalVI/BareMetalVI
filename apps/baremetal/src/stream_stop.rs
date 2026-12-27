//! `BAREMETAL_STREAM_POOL_GO_ON`: runs `stream_pool::go_on` of baremetal-hle before a pass of the title's streaming regulator
//! that may end the program. The title calls what runs a pass by pointer, so a host function stands in for it. The same one
//! looks after the texture levels, `stream_pool::before_pass`, for that switch or `BAREMETAL_STREAM_SQUEEZE_FLOOR_MB`.

use std::path::Path;
use std::sync::OnceLock;

use anyhow::Result;
use baremetal_core::switches::{STREAM_POOL_GO_ON, STREAM_SQUEEZE_FLOOR_MB};
use baremetal_hle::modules::xmem_physical::stream_pool::{about_to_stop, before_pass, go_on};
use baremetal_loader::native::NativeImage;
use baremetal_loader::stream_pool::{REGULATOR_PASSES, Squeeze, Stop, squeeze, stop};
use baremetal_rt::{Binding, Cpu, Lifted, call_aside, import_thunk, is_lifted, replace};

struct Pass {
    stop: Option<Stop>,
    squeeze: Option<Squeeze>,
    own: [Lifted; REGULATOR_PASSES.len()],
    go_on: u64,
}

static PASS: OnceLock<Pass> = OnceLock::new();

/// For the title's main image, before its `unit` is attached.
pub fn install(unit: &Path, image: &NativeImage) -> Result<()> {
    // SAFETY: the image is mapped.
    let stop = unsafe { stop(image.base(), image.len()) };
    // SAFETY: as above.
    let squeeze = (stop.is_some() || STREAM_SQUEEZE_FLOOR_MB.var().is_ok())
        .then(|| unsafe { squeeze(image.base(), image.len()) })
        .flatten();
    if stop.is_none() && squeeze.is_none() {
        return Ok(());
    }
    // Without them the title runs as it is.
    if let Some(at) = REGULATOR_PASSES.iter().find(|&&at| !is_lifted(unit, at)) {
        eprintln!(
            "baremetal: {}, {}: the lift has no function at title+{at:#x}; the title may stop itself",
            STREAM_POOL_GO_ON.name, STREAM_SQUEEZE_FLOOR_MB.name
        );
        return Ok(());
    }
    let go_on = import_thunk("streaming goes on", Binding::Raw(aside))?;
    let own = [
        replace(unit, REGULATOR_PASSES[0], stand_in::<0>)?,
        replace(unit, REGULATOR_PASSES[1], stand_in::<1>)?,
    ];
    let _ = PASS.set(Pass {
        stop,
        squeeze,
        own,
        go_on,
    });
    Ok(())
}

unsafe extern "C" fn stand_in<const I: usize>(c: *mut Cpu) {
    let pass = PASS.get().expect("set before the image is attached");
    if let Some(squeeze) = &pass.squeeze {
        before_pass(squeeze);
    }
    // SAFETY: the title's call, which the lifted function goes on with.
    unsafe {
        if pass.stop.as_ref().is_some_and(about_to_stop) {
            call_aside(c, pass.go_on);
        }
        pass.own[I](c);
    }
}

unsafe extern "C" fn aside(_c: *mut Cpu) {
    if let Some(stop) = PASS.get().and_then(|pass| pass.stop.as_ref()) {
        go_on(stop);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_core::switches::{LIFT_DIR, STREAM_POOL_MB, STREAM_SQUEEZE_STEP_MB};
    use baremetal_hle::modules::xmem_physical::stream_pool;

    /// One pass of the title's own regulator, called as the title calls it, on the title's own image with the data made by
    /// hand: the title stands still for loading, a request did not fit, and three passes found nothing to throw out.
    /// Ends the program if the title stops itself, so [`the_title_stops_itself_without_the_cure_only`] runs it.
    #[test]
    #[ignore = "ends the program without the cure; run by the test below"]
    fn a_pass_in_a_full_pool() {
        const QUEUE: usize = 0x6008;
        if STREAM_POOL_MB.var().is_err() {
            return;
        }
        let dir = LIFT_DIR.var_os().unwrap();
        let exe = std::fs::read_dir(Path::new(&dir).join("input"))
            .unwrap()
            .map(|file| file.unwrap().path())
            .find(|file| file.extension().is_some_and(|e| e == "exe"))
            .unwrap();
        crate::native_arch::start().unwrap();
        let image = NativeImage::map(&std::fs::read(&exe).unwrap(), None).unwrap();
        crate::native_arch::attach(&exe.file_name().unwrap().to_string_lossy(), &image).unwrap();
        let floor = STREAM_SQUEEZE_FLOOR_MB.var().is_ok();
        assert_eq!(PASS.get().is_some(), STREAM_POOL_GO_ON.on() || floor);
        let base = image.base();
        // SAFETY: mapped for good, and nothing has run yet.
        unsafe {
            let (mb, books) = baremetal_loader::stream_pool::asked(base, image.len()).unwrap();
            stream_pool::hold(mb, books);
        }
        let resolver = baremetal_hle::HleResolver::new(baremetal_hle::HostPolicy::default());
        let zero = baremetal_loader::UnimplementedPolicy::ReturnZero;
        crate::native_arch::bind(&image, &resolver, zero).unwrap();

        let block = || vec![0u64; (1 << 20) / 8].leak().as_mut_ptr() as usize;
        let [teb, stack, own, streamer, regulator, rest] = std::array::from_fn(|_| block());
        let [threads, allocator, table, loads, workers] =
            std::array::from_fn(|i| rest + i * 0x4000);
        // SAFETY: every address below is in the image or in one of the blocks.
        let put = |at: usize, value: usize| unsafe { (at as *mut usize).write(value) };
        // SAFETY: as above.
        let byte = |at: usize, value: u8| unsafe { ((base + at) as *mut u8).write(value) };
        let thunk = |name, f| import_thunk(name, Binding::Raw(f)).unwrap() as usize;
        put(teb + 0x30, teb);
        put(teb + 0x58, threads);
        (0..512).for_each(|i| put(threads + 8 * i, own));
        put(own + 8, 1);
        // The thread's number, the list of streamed things as already held, and its allocator.
        put(own + 0x1450, 1 << 32);
        put(own + 0x7a8, 1);
        put(own + 0x13a8, allocator);
        put(allocator, table);
        put(table, thunk("test: memory", memory));
        put(table + 0xc8, thunk("test: whose memory", yes));
        put(table + 0x10, thunk("test: memory back", yes));
        // An empty list of streamed things, and one of loads whose lock is free.
        put(base + 0x764_b240, streamer);
        put(base + 0x8fd_ce30, loads);
        put(loads + 0xb0, (u32::MAX as usize) << 32);
        // The title's job queues, and one worker that sleeps: to wake it runs the jobs.
        let queues = vec![0u32; 8 * QUEUE / 4].leak().as_mut_ptr() as usize;
        for cell in 0..8 * 0x800 {
            let (queue, cell) = (queues + cell / 0x800 * QUEUE, cell % 0x800);
            // SAFETY: in the queues.
            unsafe { ((queue + 8 + 4 * cell) as *mut u32).write(cell as u32) };
        }
        put(base + 0x71b_fd00, workers);
        put(base + 0x71b_fd08, queues);
        put(base + 0x71b_fd10, 1 << 32);
        put(base + 0x679_3b18, thunk("test: a worker wakes", worker));
        QUEUES.set(queues).unwrap();

        put(base + 0x745_5e68, regulator);
        put(regulator + Stop::VAIN, Stop::PASSES as usize);
        byte(0x98d_26d0, 1);
        byte(0x744_6278, 2);
        // The title leaves out the throwing out itself, of which there is nothing.
        byte(0x77a_e3a2, 1);
        // The pool is full, 170 MiB of it texture levels, and the title has begun to take them away.
        const POOL: usize = 2000 << 20;
        put(base + 0x9c3_e060, POOL);
        put(base + 0x98d_26d8, POOL);
        put(base + 0x9c3_e120, 170 << 20);
        // SAFETY: the blocks live on.
        unsafe {
            baremetal_rt::thread_init(
                teb as *mut u8,
                stack as *mut u8,
                (stack + (1 << 20)) as *mut u8,
            )
        };
        eprintln!("the pass begins");
        baremetal_rt::call_guest(base as u64 + u64::from(REGULATOR_PASSES[1]), &[], 0);
        // SAFETY: as above.
        let vain = unsafe { ((regulator + Stop::VAIN) as *const u32).read() };
        eprintln!("the pass has ended, {vain} in vain");
        if std::env::var_os("TEST_WORLD_RUNS").is_some() {
            byte(0x744_6278, 0);
            before_pass(PASS.get().unwrap().squeeze.as_ref().unwrap());
        }
        // How far the title wants to be below the pool's size, a second after it began.
        // (It has chosen levels before, and its clock runs at 10 MHz.)
        byte(0x98c_c2a6, 1);
        byte(0x6c3_92e8, 3);
        // SAFETY: in the image.
        unsafe { ((base + 0x9e4_f5c0) as *mut f32).write(1e-7) };
        for wait in [0, 1100] {
            std::thread::sleep(std::time::Duration::from_millis(wait));
            baremetal_rt::call_guest(base as u64 + 0x3e4_46e0, &[], 0);
        }
        // SAFETY: in the image.
        let below = unsafe { ((base + 0x98c_c298) as *const usize).read() };
        eprintln!("texture levels give way by {} MiB", below >> 20);
    }

    static QUEUES: OnceLock<usize> = OnceLock::new();

    unsafe extern "C" fn memory(c: *mut Cpu) {
        // SAFETY: the title's call.
        unsafe { (*c).r[baremetal_rt::reg::RAX] = vec![0u64; 512].leak().as_mut_ptr() as u64 };
    }

    unsafe extern "C" fn yes(c: *mut Cpu) {
        // SAFETY: the title's call.
        unsafe { (*c).r[baremetal_rt::reg::RAX] = 1 };
    }

    unsafe extern "C" fn worker(_c: *mut Cpu) {
        // The jobs that count what is missing have the priority 4.
        let queue = QUEUES.get().unwrap() + 4 * 0x6008;
        // SAFETY: the title has just put so many jobs there, each beginning with its function.
        unsafe {
            for i in 0..(queue as *const u32).read() as usize {
                let job = ((queue + 0x2008 + 8 * i) as *const u64).read();
                baremetal_rt::call_guest((job as *const u64).read(), &[job], 0);
            }
        }
        eprintln!("a worker has counted what is missing");
    }

    #[test]
    #[ignore = "needs the lifted title: BAREMETAL_LIFT_DIR, with the file it was lifted from in input/"]
    fn the_title_stops_itself_without_the_cure_only() {
        let run_in = |world_runs: bool, go_on: &str, floor: &str, step: &str| {
            let test = "stream_stop::tests::a_pass_in_a_full_pool";
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--ignored", "--exact", "--nocapture", test])
                .env(STREAM_POOL_MB.name, "2000")
                .env(STREAM_POOL_GO_ON.name, go_on)
                .env(STREAM_SQUEEZE_FLOOR_MB.name, floor)
                .env(STREAM_SQUEEZE_STEP_MB.name, step)
                .envs(world_runs.then_some(("TEST_WORLD_RUNS", "1")))
                .output()
                .unwrap();
            let said = String::from_utf8_lossy(&out.stderr).into_owned();
            eprintln!(
                "-- with {go_on}, floor {floor}, step {step}: {}\n{said}",
                out.status
            );
            assert!(said.contains("the pass begins"));
            (out.status.success(), said)
        };
        let run = |go_on, floor, step| run_in(false, go_on, floor, step);
        let (went_on, said) = run("0", "0", "");
        assert!(!went_on && said.contains("int3/ud2 (in f_2279a30"));
        assert!(said.contains("a worker has counted what is missing"));
        let (went_on, said) = run("1", "0", "");
        assert!(went_on && said.contains("the pass has ended, 0 in vain"));
        assert!(said.contains("texture levels give way by 2000 MiB"));
        let (went_on, said) = run("1", "256", "");
        assert!(went_on && said.contains("texture levels give way by 0 MiB"));
        // With a lower floor than there is: down to it at once; bit by bit only while the title does not wait.
        let (went_on, said) = run("1", "100", "");
        assert!(went_on && said.contains("texture levels give way by 70 MiB"));
        let (went_on, said) = run("1", "100", "64");
        assert!(went_on && said.contains("texture levels give way by 70 MiB"));
        let (went_on, said) = run_in(true, "1", "100", "64");
        assert!(went_on && said.contains("texture levels give way by 0 MiB"));
    }
}

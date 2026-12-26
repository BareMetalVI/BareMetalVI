//! A host function in the place of a lifted one: it runs at every call by pointer, may call lifted code itself without
//! touching the stack of the code that was running, and hands the call on.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use baremetal_hle::arm64;
use baremetal_loader::native::NativeImage;
use baremetal_rt::{Binding, Cpu, Lifted};

static LIFTED: OnceLock<Lifted> = OnceLock::new();
static THUNK: OnceLock<u64> = OnceLock::new();
static CALLS: AtomicU64 = AtomicU64::new(0);
static NESTED: AtomicU64 = AtomicU64::new(0);
static INSIDE: AtomicBool = AtomicBool::new(false);
/// The addresses of the image's `live` and `carrier`.
static IMAGE: OnceLock<[u64; 2]> = OnceLock::new();

unsafe extern "C" fn stand_in(c: *mut Cpu) {
    CALLS.fetch_add(1, Ordering::Relaxed);
    // SAFETY: c is what the runtime entered us with.
    unsafe {
        if !INSIDE.swap(true, Ordering::Relaxed) {
            baremetal_rt::call_aside(c, THUNK.get().copied().unwrap());
            INSIDE.store(false, Ordering::Relaxed);
        }
        LIFTED.get().unwrap()(c);
    }
}

unsafe extern "C" fn aside(_c: *mut Cpu) {
    let [live, carrier] = *IMAGE.get().unwrap();
    NESTED.store(
        baremetal_rt::call_guest(live, &[carrier, 1000], 0).0,
        Ordering::Relaxed,
    );
}

#[test]
fn a_host_function_stands_in_for_a_lifted_one_and_leaves_its_callers_stack_alone() {
    baremetal_rt::open(&common::runtime_dylib()).expect("open");
    let (pe, unit) = common::build_unit("hookprobe", "hookprobe.c", &[], &[]);
    let image = NativeImage::map(&pe, None).expect("map");
    let address = |name: &str| image.export(name).unwrap();
    let rva = (address("carrier") - image.base()) as u32;
    assert!(baremetal_rt::is_lifted(&unit, rva));
    assert!(
        baremetal_rt::replace(&unit, rva + 1, stand_in).is_err(),
        "no function starts there"
    );
    IMAGE
        .set([address("live") as u64, address("carrier") as u64])
        .unwrap();
    THUNK
        .set(baremetal_rt::import_thunk("aside", Binding::Raw(aside)).unwrap())
        .unwrap();
    assert!(
        LIFTED
            .set(baremetal_rt::replace(&unit, rva, stand_in).unwrap())
            .is_ok()
    );
    // SAFETY: the image stays mapped for the process.
    unsafe {
        baremetal_rt::attach_unit(&unit, image.base() as *mut u8, image.len()).expect("attach")
    };
    arm64::install();

    // x * 3, and the sixteen numbers from x on that lie on the stack during the call.
    let expected = |x: u64| 3 * x + 16 * x + 120;
    // SAFETY: an export with the arguments it takes.
    let got = unsafe { arm64::call_win64(address("live"), &[address("carrier") as u64, 5]) };
    assert_eq!(got, expected(5));
    assert_eq!(NESTED.load(Ordering::Relaxed), expected(1000));
    assert_eq!(CALLS.load(Ordering::Relaxed), 2);
}

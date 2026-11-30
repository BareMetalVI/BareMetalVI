//! Optional reporting of HLE writes, installed by the native host at startup.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Destination {
    DirectStorageAddress(usize),
    DirectStoragePool {
        id: usize,
        offset: usize,
    },
    #[cfg(target_os = "macos")]
    ReadFile(usize),
}

static HOOK: OnceLock<fn(Destination, usize)> = OnceLock::new();

pub fn set_hook(hook: fn(Destination, usize)) {
    let _ = HOOK.set(hook);
}

pub(crate) fn report(destination: Destination, bytes: usize) {
    if bytes == 0 {
        return;
    }
    #[cfg(all(test, not(windows)))]
    REPORTS.with(|reports| {
        if let Some(reports) = reports.borrow_mut().as_mut() {
            reports.push((destination, bytes));
        }
    });
    if let Some(hook) = HOOK.get() {
        hook(destination, bytes);
    }
}

#[cfg(all(test, not(windows)))]
thread_local! {
    static REPORTS: std::cell::RefCell<Option<Vec<(Destination, usize)>>> = const {
        std::cell::RefCell::new(None)
    };
}

#[cfg(all(test, not(windows)))]
pub(crate) fn reports_during(f: impl FnOnce()) -> Vec<(Destination, usize)> {
    REPORTS.with(|reports| *reports.borrow_mut() = Some(Vec::new()));
    f();
    REPORTS.with(|reports| reports.borrow_mut().take().unwrap())
}

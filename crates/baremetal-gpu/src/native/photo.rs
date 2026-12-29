//! The picture for the title's own screenshot call (its photo mode): asked for by the system
//! layer, taken from the next present the submit thread runs (`present_dump::presented`).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::time::Duration;

/// A finished picture: `width` by `height` pixels of eight bits red, green and blue, no padding.
#[derive(Debug, PartialEq, Eq)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Whether [`WANTED`] holds a request: all a present without one reads.
static ANY: AtomicBool = AtomicBool::new(false);
static WANTED: Mutex<Option<Sender<Picture>>> = Mutex::new(None);

fn set_wanted(to: Option<Sender<Picture>>) -> Option<Sender<Picture>> {
    let mut wanted = WANTED.lock().unwrap_or_else(|e| e.into_inner());
    ANY.store(to.is_some(), Ordering::Relaxed);
    std::mem::replace(&mut *wanted, to)
}

/// Waits up to `limit` for the next presented picture; an error, with the reason, for none. One
/// caller at a time.
pub fn next_picture(limit: Duration) -> Result<Picture, &'static str> {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let (send, receive) = mpsc::channel();
    set_wanted(Some(send));
    let picture = receive.recv_timeout(limit);
    // A request nobody took must not make a later present read its picture back.
    set_wanted(None);
    picture.map_err(|e| match e {
        RecvTimeoutError::Timeout => "no picture was presented in time",
        RecvTimeoutError::Disconnected => "the presented picture could not be read back",
    })
}

/// The request the present being run answers, if there is one. Dropped unanswered, it fails.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(super) fn claim() -> Option<Sender<Picture>> {
    if !ANY.load(Ordering::Relaxed) {
        return None;
    }
    set_wanted(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test, as the request is one per process.
    #[test]
    fn a_request_is_answered_once_fails_when_dropped_and_ends_at_its_limit() {
        let claimed = || {
            loop {
                if let Some(sender) = claim() {
                    return sender;
                }
                std::thread::yield_now();
            }
        };
        let long = Duration::from_secs(20);
        assert!(claim().is_none(), "nobody asked");

        let asking = std::thread::spawn(move || next_picture(long));
        let picture = || Picture {
            width: 1,
            height: 1,
            rgb: vec![1, 2, 3],
        };
        claimed().send(picture()).unwrap();
        assert_eq!(asking.join().unwrap(), Ok(picture()));
        assert!(claim().is_none(), "answered");

        let asking = std::thread::spawn(move || next_picture(long));
        drop(claimed());
        assert!(asking.join().unwrap().is_err(), "dropped");

        assert!(
            next_picture(Duration::from_millis(1)).is_err(),
            "no present"
        );
        assert!(claim().is_none(), "withdrawn");
    }
}

//! `BAREMETAL_PRESENT_BESIDE=2`: the made pictures of `BAREMETAL_PRESENT_INTERPOLATION=scene` on a command
//! queue of their own, so that the title's next command buffers need not wait for them.
//!
//! The title's queue copies what a made picture reads (the picture, its depth, motion and interface) and draws
//! the real one. Everything else, up to the made picture with the interface over it, runs on our queue and
//! touches nothing of the title's. Metal orders textures within one queue only, so each queue has an event
//! that it alone raises: ours waits for the copies, and the title's next copies, which write over the older of
//! the two pictures, wait until the made picture has read it. An event for each queue is what WinMac's
//! asynchronous made pictures have (sahib453/WinMac #578); the code is ours.
//!
//! A command buffer that fails raises nothing: its completion handler does, and a stop raises both events with
//! all others ([`crate::gfx::stop_gpu`]).

use crate::frame_time::{Metric, count};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::ptr::NonNull;
use std::sync::Mutex;

type Event = Retained<ProtocolObject<dyn MTLSharedEvent>>;
pub(crate) type Buffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// Our queue and the two events.
pub(crate) struct Side {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Raised by our command buffers on the title's queue, and the last value one was given.
    title: Event,
    told: u64,
    /// Raised by those on our queue.
    made: Event,
    done: u64,
}

fn wait(cb: &ProtocolObject<dyn MTLCommandBuffer>, event: &Event, value: u64) {
    cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&**event), value);
}

/// Ends `cb` with raising `event` from `last` by one, after whoever raises it to `last`: buffers of one queue
/// that share no texture may end in any order.
fn raise(cb: &ProtocolObject<dyn MTLCommandBuffer>, event: &Event, last: u64) {
    if event.signaledValue() < last {
        wait(cb, event, last);
    }
    cb.encodeSignalEvent_value(ProtocolObject::from_ref(&**event), last + 1);
    let event = event.clone();
    let done = block2::RcBlock::new(move |cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
        // SAFETY: Metal passes the command buffer that completed.
        if unsafe { cb.as_ref() }.error().is_some() {
            pay(&event, last + 1);
        }
    });
    // SAFETY: Metal retains the completion block until the callback runs.
    unsafe { cb.addCompletedHandler(&*done as *const _ as *mut _) };
}

/// Raises `event` for a command buffer that failed, unless a later one has.
fn pay(event: &Event, value: u64) {
    if event.signaledValue() < value {
        event.setSignaledValue(value);
    }
}

impl Side {
    pub(crate) fn new(dev: &ProtocolObject<dyn MTLDevice>) -> Option<Self> {
        let event = || dev.newSharedEvent().map(crate::gfx::track_event);
        Some(Self {
            queue: dev.newCommandQueue()?,
            title: event()?,
            told: 0,
            made: event()?,
            done: 0,
        })
    }

    /// Holds `cb`, new on the title's queue, until the last made picture is done.
    pub(crate) fn after_made(&self, cb: &ProtocolObject<dyn MTLCommandBuffer>) {
        if self.made.signaledValue() < self.done {
            count(Metric::InterpHeld, 1);
            wait(cb, &self.made, self.done);
        }
    }

    /// A command buffer on our queue that starts after the next one [`Self::tell`] is given.
    pub(crate) fn buffer(&self) -> Option<Buffer> {
        let cb = self.queue.commandBuffer()?;
        wait(&cb, &self.title, self.told + 1);
        Some(cb)
    }

    /// Ends `cb`, on the title's queue, with telling ours. Commit it next.
    pub(crate) fn tell(&mut self, cb: &ProtocolObject<dyn MTLCommandBuffer>) {
        raise(cb, &self.title, self.told);
        self.told += 1;
    }

    /// Commits a [`Self::buffer`] whose copies are committed.
    pub(crate) fn commit(&mut self, cb: &ProtocolObject<dyn MTLCommandBuffer>) {
        raise(cb, &self.made, self.done);
        self.done += 1;
        cb.commit();
    }
}

/// When the last made picture was drawn and which buffers of the title's ran lately, in host seconds.
struct Lately {
    made: [f64; 2],
    /// What of `made` no buffer of the title's was counted in yet: they overlap each other.
    left: f64,
    title: [[f64; 2]; 32],
    next: usize,
}

static LATELY: Mutex<Lately> = Mutex::new(Lately {
    made: [0.0; 2],
    left: 0.0,
    title: [[0.0; 2]; 32],
    next: 0,
});

impl Lately {
    fn shared(&mut self, [start, end]: [f64; 2]) -> f64 {
        let both = (end.min(self.made[1]) - start.max(self.made[0])).clamp(0.0, self.left);
        self.left -= both;
        both
    }

    /// Returns the seconds of the last made picture that this buffer of the title's ran beside.
    fn title(&mut self, ran: [f64; 2]) -> f64 {
        self.title[self.next] = ran;
        self.next = (self.next + 1) % self.title.len();
        self.shared(ran)
    }

    /// Returns the seconds of this made picture that buffers of the title's ran beside.
    fn made(&mut self, ran: [f64; 2]) -> f64 {
        (self.made, self.left) = (ran, ran[1] - ran[0]);
        self.title.map(|title| self.shared(title)).iter().sum()
    }
}

fn beside(look: impl FnOnce(&mut Lately) -> f64) {
    let seconds = look(&mut LATELY.lock().unwrap_or_else(|e| e.into_inner()));
    count(Metric::InterpShared, (seconds * 1e9) as u64);
}

/// A traced command buffer of the title's ran on the GPU from `start` to `end`.
pub(crate) fn title_ran(start: f64, end: f64) {
    beside(|l| l.title([start, end]));
}

/// A made picture's did, on whichever queue.
pub(crate) fn made_ran(start: f64, end: f64) {
    if crate::frame_time::enabled() {
        beside(|l| l.made([start, end]));
    }
}

#[cfg(test)]
#[path = "present_aside_tests.rs"]
mod tests;

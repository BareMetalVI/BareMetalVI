//! `BAREMETAL_IDLE_CURSOR_HIDE=1` (#845, experiment): hides the cursor once it has rested over the
//! game picture of the active window, as video players do. A lead from #812, not verified: a
//! visible cursor over the picture coincided with the GPU slow mode there. AppKit shows the cursor
//! again on the next mouse move (`+[NSCursor setHiddenUntilMouseMoves:]`).

use std::time::{Duration, Instant};

use objc2::runtime::{AnyObject, Bool};
use objc2::{class, msg_send};
use objc2_foundation::{NSPoint, NSRect};

/// How long the cursor rests before it is hidden.
const REST: Duration = Duration::from_millis(1500);

/// Where the cursor rests and since when; [`IdleCursor::update`] runs once per event-loop turn.
pub(crate) struct IdleCursor {
    at: (f64, f64),
    since: Instant,
    hidden: bool,
}

impl IdleCursor {
    /// `None` unless the switch is on.
    pub(crate) fn new(now: Instant) -> Option<Self> {
        let on = baremetal_core::switches::IDLE_CURSOR_HIDE.on();
        on.then_some(Self {
            at: (f64::NAN, f64::NAN),
            since: now,
            hidden: false,
        })
    }

    /// Notes where the cursor is, and hides it if it should be ([`should_hide`]).
    ///
    /// # Safety
    ///
    /// On the AppKit main thread, with `window` the live game window.
    pub(crate) unsafe fn update(&mut self, window: &AnyObject, now: Instant, active: bool) {
        // SAFETY: properties of the live window and its content view, on the main thread.
        let (at, size) = unsafe {
            let at: NSPoint = msg_send![window, mouseLocationOutsideOfEventStream];
            let view: *mut AnyObject = msg_send![window, contentView];
            let frame: NSRect = msg_send![view, frame];
            (at, frame.size)
        };
        let point = (at.x, at.y);
        if point != self.at {
            // It moved, so AppKit shows it again.
            (self.at, self.since, self.hidden) = (point, now, false);
        }
        let over = (0.0..size.width).contains(&at.x) && (0.0..size.height).contains(&at.y);
        if should_hide(active && over, self.hidden, now - self.since) {
            // SAFETY: a class method of NSCursor, on the main thread.
            let _: () = unsafe { msg_send![class!(NSCursor), setHiddenUntilMouseMoves: Bool::YES] };
            self.hidden = true;
        }
    }
}

/// Whether to hide the cursor: it rests over the picture of the active window and is not hidden
/// already. While the mouse is captured the window has hidden the cursor and it never moves.
fn should_hide(over_active: bool, hidden: bool, rested: Duration) -> bool {
    over_active && !hidden && rested >= REST
}

#[cfg(test)]
mod tests {
    use super::{REST, should_hide};
    use std::time::Duration;

    #[test]
    fn a_cursor_hides_once_after_resting_over_the_active_window() {
        let ms = Duration::from_millis;
        assert!(should_hide(true, false, REST));
        assert!(
            !should_hide(true, false, REST - ms(1)),
            "not rested long enough"
        );
        assert!(
            !should_hide(false, false, REST + ms(1)),
            "outside the picture or inactive"
        );
        assert!(
            !should_hide(true, true, REST + ms(1)),
            "hidden already until it moves"
        );
    }
}

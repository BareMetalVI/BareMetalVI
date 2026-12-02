//! `BAREMETAL_IDLE_CURSOR_HIDE=1` (#845): hides the cursor once it has rested over the active
//! game window for a moment, the way video players do. A visible cursor over the game's layer
//! coincides with the GPU slow mode of #812. The guess is that WindowServer then composites
//! every frame, which is not verified. Any mouse motion shows the cursor again: AppKit's
//! `setHiddenUntilMouseMoves:` does that itself. While the mouse is captured, the cursor is
//! already hidden and this does nothing.

use std::time::{Duration, Instant};

use objc2::runtime::{AnyObject, Bool};
use objc2::{class, msg_send};
use objc2_foundation::{NSPoint, NSRect};

/// How long the cursor rests before it is hidden.
const IDLE: Duration = Duration::from_millis(1500);

/// Whether a resting cursor should be hidden now.
fn should_hide(over_active_game: bool, captured: bool, hidden: bool, rested: Duration) -> bool {
    over_active_game && !captured && !hidden && rested >= IDLE
}

/// Tracks where the cursor rests; [`IdleCursor::update`] runs once per event-loop pass.
pub(crate) struct IdleCursor {
    at: Option<NSPoint>,
    since: Instant,
    hidden: bool,
}

impl IdleCursor {
    /// `None` unless the switch is on.
    pub(crate) fn new(now: Instant) -> Option<Self> {
        baremetal_core::switches::IDLE_CURSOR_HIDE
            .on()
            .then_some(Self {
                at: None,
                since: now,
                hidden: false,
            })
    }

    /// `active` is whether the game window is key and the app active, `captured` whether the
    /// mouse is captured.
    ///
    /// # Safety
    ///
    /// On the AppKit main thread, with `window` the live game window.
    pub(crate) unsafe fn update(
        &mut self,
        window: &AnyObject,
        now: Instant,
        active: bool,
        captured: bool,
    ) {
        // SAFETY: class methods and properties of live AppKit objects, on the main thread.
        let (at, content) = unsafe {
            let at: NSPoint = msg_send![class!(NSEvent), mouseLocation];
            let view: *mut AnyObject = msg_send![window, contentView];
            let frame: NSRect = msg_send![view, frame];
            let content: NSRect = msg_send![window, convertRectToScreen: frame];
            (at, content)
        };
        if self.at.is_none_or(|p| p.x != at.x || p.y != at.y) {
            // It moved: AppKit has shown it again if it was hidden.
            self.at = Some(at);
            self.since = now;
            self.hidden = false;
        }
        let inside = at.x >= content.origin.x
            && at.y >= content.origin.y
            && at.x < content.origin.x + content.size.width
            && at.y < content.origin.y + content.size.height;
        if should_hide(active && inside, captured, self.hidden, now - self.since) {
            // SAFETY: a class method of NSCursor, on the main thread.
            let _: () = unsafe { msg_send![class!(NSCursor), setHiddenUntilMouseMoves: Bool::YES] };
            self.hidden = true;
            tracing::debug!("idle cursor hidden over the game window (#845)");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cursor_hides_only_after_resting_over_the_active_window() {
        let rested = IDLE + Duration::from_millis(1);
        assert!(should_hide(true, false, false, rested));
        assert!(!should_hide(
            true,
            false,
            false,
            IDLE - Duration::from_millis(1)
        ));
        assert!(
            !should_hide(false, false, false, rested),
            "outside the window or inactive"
        );
        assert!(
            !should_hide(true, true, false, rested),
            "captured: already hidden"
        );
        assert!(
            !should_hide(true, false, true, rested),
            "hidden once until it moves"
        );
    }
}

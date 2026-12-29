BareMetalVI
-----------
This program is free software under the GNU General Public License, version 3 or (at your option) any later
version. See LICENSE.

Button prompts (BAREMETAL_BUTTON_HINTS)
---------------------------------------
The files below were ported in December 2026 from the Silvex engine (https://github.com/zidhuship/silvex), which
took them from WinMac, and were changed here: other names, the Mac's fonts through Core Text in place of Windows
GDI, and the title reached through this project's lifted calls. Both projects are GPL-3.0-or-later. The WinMac
contributors neither made nor checked the changes.

Contains code from WinMac by sahib453 and the WinMac contributors
https://github.com/sahib453/WinMac

    crates/baremetal-formats/src/gfx.rs
    crates/baremetal-formats/src/abc.rs
    crates/baremetal-core/src/pad.rs
    crates/baremetal-game/src/prompts.rs
    crates/baremetal-game/src/prompts/hook.rs
    crates/baremetal-game/src/prompts/mouse_icons.rs
    crates/baremetal-game/src/prompts/nintendo.rs
    crates/baremetal-game/src/prompts/playstation.rs
    crates/baremetal-game/src/prompts/font.rs (its interface; the Core Text reader is new)
    crates/baremetal-hle/src/modules/gameinput_bind.rs, controls-pc.txt
    crates/baremetal-hle/src/modules/gameinput_play.rs, gameinput_camera.rs
    apps/baremetal/src/title_controls.rs (the reads of the title's state)
    apps/baremetal/src/button_hints.rs (the method and two image offsets)

WinMac's notice adds this term under section 7 b) of the GPL, version 3: whoever passes on any of that code, in
source or binary form, changed, translated or ported, keeps the two credit lines above in the NOTICE or README of
what is passed on.

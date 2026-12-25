# `BAREMETAL_RENDER_FOLD_CLEARS`

The next render pass that draws into a cleared target clears it as it loads it. Without the
switch every clear is a render pass of its own, which stores the target for the next one to load.

## Default

`0`.

## Values

`1` folds a clear if all of this holds inside one submission:

- It clears the whole view, not rectangles.
- The next pass that attaches the texture attaches the very view the clear names, and all its
  attachments have that view's size, sample count and number of layers.
- Nothing in between can reach the texture: no other clear, no copy (nor one between a depth
  texture and its colour twin), no draw or dispatch that names it or may read any texture.
- No draw of that pass can read it. A draw that may read any texture passes if it writes every
  plane the clear names: D3D12 lets a draw read no plane that it writes.

`verify` finds the same clears, but each keeps its pass and writes a wrong value there: magenta,
the other half of the depth range, the inverse stencil. The pass that draws next clears for real,
so the picture shows whatever reads the target too early. A write in between that the check missed
would be lost without such a sign, as with `1`; the same check finds reads and writes. `verify`
counts no mismatches: to compare both ways the host would have to draw everything twice.

`BAREMETAL_AB_SCHEDULE` switches it inside a run. It does nothing with
`BAREMETAL_FENCE_ON_BARRIER=1`, where the pass of a clear can be the one that waits for the
title's barrier.

## Measured effect

`clears_folded` on the `frame time:` line counts them, and `passes_render` falls by as many (with
`verify` it stays). In three captured outdoor frames 30.7 of 65.7 clears a frame fold. What that
saves in a run is not measured yet. Issue #526.

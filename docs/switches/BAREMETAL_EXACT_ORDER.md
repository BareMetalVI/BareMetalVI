# `BAREMETAL_EXACT_ORDER`

In a compute pass a wave of dispatches waits only for the waves whose memory it shares. Without the
switch each wave waits until the one before it has ended, needed or not.

## Default

`0`.

## Values

`1`: the title's barriers cut a compute pass into waves. A wave runs in the first step in which
nothing it reads is still to be written and nothing it writes is still to be read or written. All
waves of a step run together, and one barrier stands between two steps.

- What a dispatch uses comes from its program (the descriptors it reads and writes), from the
  descriptor heap (the texture or the title addresses each one shows) and from its indirect record
  and count. A texture counts as a whole, with all its levels.
- Whatever cannot be named counts as anything of its kind. A read at an index the program computes
  waits for every earlier write to a texture or a buffer, whichever it may be. A dispatch that may
  write anywhere stands alone.
- A wave stays whole, and its dispatches keep their order. The boundary between two command lists
  stays a wait for everything.
- A pass whose last look left out less than one wait for 128 uses is looked at again only every
  64th time.

`verify` keeps the order of `0`, orders every pass as `1` would and compares that with what the
title's own barriers name (`Barrier`, not the few `ResourceBarrier` calls):

- `exact_order_missing`: barriers whose resource a later wave uses without a step in between. Must
  be 0.
- `exact_order_stale`: descriptors that show another address than the one noted for them. Must be 0.
- `exact_order_unseen`: resources the title took to writing or reading and back inside a pass while
  the host saw no such use of them. Either the title prepared a resource and did not use it, or the
  host missed a use: each program and resource must be explained.

The first 64 of the first and the last kind are named in the log (`exact order:`).

`BAREMETAL_AB_SCHEDULE` switches it inside a run, from the next submission on.

## Measured effect

`exact_order_left` on the `frame time:` line counts the waits left out, `exact_order` is the time
the submit thread takes for it. In a captured street frame the rule leaves out 173 of 555 waits
inside compute passes. A replay of that frame's dispatch sizes took 0.47 ms less for it. Not
measured in a run yet.

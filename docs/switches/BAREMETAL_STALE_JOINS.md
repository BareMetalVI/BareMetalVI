Takes a join of data, a mask or a spill lane with a descriptor dword that has no host value as two
variables sharing a register: the edge that brings the dword brings 0. A guess about the console
compiler's code, not a proof (see `docs/native-host-shaders.md`, "Joins of data with a stale
descriptor dword").

A sampler heap's dword is taken that way without this switch since #914, as the last retry and only
for the program that refusal stops: a program that translates, or that another reason refuses, is
untouched. A buffer's, a constant buffer's and an image's dword still need the switch: those dwords
can reach a reader that means them, so the wider guess stays opt-in until a run shows it pays.

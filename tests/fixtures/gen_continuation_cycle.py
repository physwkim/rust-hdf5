#!/usr/bin/env python3
"""Generate the fixtures of `tests/continuation_cycle.rs`: the dataset "d" of
`gen_continuation_order.py` (int32[4], chunk 0 holding two continuation
messages, to the chunk with attribute "big0" and to the chunk with "big1",
"big2", "late" in v1 or "late" in v2), with a continuation message patched to
name a chunk already loaded.

  continuation_cycle_v1_<which>.h5 : version-1 header (libver earliest).
  continuation_cycle_v2_<which>.h5 : version-2 header (libver latest), each
                                     patched chunk resealed.
    <which> "dup"     chunk 0's second continuation names the first's chunk.
            "back"    the last attribute of the last chunk retyped to a
                      continuation back to the first continuation chunk.
            "chunk0"  chunk 0's second continuation names chunk 0, with the
                      length of its whole image; in v1 named as 24 bytes and
                      the prefix count raised to 16, so the prefix reads as
                      one 16-byte message.

Regenerate with:  python3 gen_continuation_cycle.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import struct

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_continuation_order.py")).read()
exec(src[:src.index("BAD = {")])

for libver, stem, neighbour in [("earliest", "continuation_cycle_v1", False),
                                ("latest", "continuation_cycle_v2", True)]:
    base = f"{stem}_base.h5"
    with h5py.File(base, "w", libver=libver) as f:
        d = f.create_dataset("d", data=np.arange(4, dtype="<i4"))
        if neighbour:
            f.create_dataset("e", data=np.arange(4, dtype="<i4"))
        d.attrs["small"] = np.int32(1)
        for i in range(3):
            d.attrs[f"big{i}"] = np.arange(40, dtype="<f8")
        del d.attrs["small"]
        d.attrs["late"] = np.arange(60, dtype="<f8")
    with h5py.File(base, "r") as f:
        addr = h5py.h5g.get_objinfo(f.id, b"d").objno[0]
    clean = open(base, "rb").read()
    os.remove(base)
    cs, v2 = chunks(clean, addr)
    env = 4 if v2 else 8
    conts = [at for at, t, _ in messages(clean, cs[0], v2) if t == 0x10]
    assert len(cs) == 3 and len(conts) == 2, (stem, cs, conts)

    def reseal(b, c):
        if v2:
            end = c[0] + c[1] - 4
            b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[c[0]:end])))

    dup = bytearray(clean)
    dup[conts[1] + env:conts[1] + env + 16] = clean[conts[0] + env:conts[0] + env + 16]
    reseal(dup, cs[0])

    back = bytearray(clean)
    at = [m[0] for m in messages(clean, cs[2], v2) if m[1] == 0x0C][-1]
    if v2:
        back[at] = 0x10
    else:
        struct.pack_into("<H", back, at, 0x10)
    struct.pack_into("<QQ", back, at + env, cs[1][0], cs[1][1])
    reseal(back, cs[2])

    chunk0 = bytearray(clean)
    if v2:
        struct.pack_into("<QQ", chunk0, conts[1] + env, cs[0][0], cs[0][1])
    else:
        struct.pack_into("<QQ", chunk0, conts[1] + env, addr, 24)
        struct.pack_into("<H", chunk0, addr + 2, 16)
    reseal(chunk0, cs[0])

    for which, b in [("dup", dup), ("back", back), ("chunk0", chunk0)]:
        open(f"{stem}_{which}.h5", "wb").write(b)

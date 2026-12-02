#!/usr/bin/env python3
"""Generate the fixture of `tests/attribute_count_without_info.rs`: version-2
object headers (libver latest) holding compact attributes and, once patched,
no attribute info message.

  attribute_count_without_info.h5 :
    "d"  int32[4], attributes "x" = 1 and "y" = 2.
    "g"  group, attribute "z" = 3.
    "t"  committed int64, attribute "w" = 4.
  Each header's attribute info message is made a null message, its chunk
  resealed.

Regenerate with:  python3 gen_attribute_count_without_info.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import struct

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_null_message_write_back.py")).read()
exec(src[:src.index("OPENED = ")])

OUT = "attribute_count_without_info.h5"
with h5py.File(OUT, "w", libver="latest") as f:
    d = f.create_dataset("d", data=np.arange(4, dtype="<i4"))
    d.attrs["x"] = np.int32(1)
    d.attrs["y"] = np.int32(2)
    f.create_group("g").attrs["z"] = np.int32(3)
    f["t"] = np.dtype("<i8")
    f["t"].attrs["w"] = np.int32(4)
with h5py.File(OUT, "r") as f:
    addrs = {n: h5py.h5g.get_objinfo(f.id, n.encode()).objno[0] for n in ["d", "g", "t"]}
b = bytearray(open(OUT, "rb").read())
for name, addr in addrs.items():
    cs, v2 = chunks(b, addr)
    assert v2
    hit = [(c, m) for c in cs for m in messages(b, c, v2) if m[1] == 0x15]
    assert len(hit) == 1, (name, hit)
    chunk, (at, _, _) = hit[0]
    b[at] = 0
    end = chunk[0] + chunk[1] - 4
    b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[chunk[0]:end])))
open(OUT, "wb").write(b)

with h5py.File(OUT, "r") as f:
    for name, attrs in [("d", ["x", "y"]), ("g", ["z"]), ("t", ["w"])]:
        o = f[name]
        assert h5py.h5o.get_info(o.id).num_attrs == 0, name
        assert sorted(o.attrs) == attrs, name

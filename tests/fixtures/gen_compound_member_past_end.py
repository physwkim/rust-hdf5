#!/usr/bin/env python3
"""Generate the fixture of `tests/compound_member_past_end.rs`: int32[4]
datasets (libver earliest, version-1 headers) each carrying compact
attributes "x" then "good" = int32 7, "x" a version-1 compound {a: int32 @0,
b: int32 @4} of 8 bytes patched so "b" runs past the compound's end.

  compound_member_past_end.h5, dataset = how "b" of "x" is patched:
    "array_past_end"  a version-1 array member of dims [2]: int32[2] @4 ends
                      at byte 12, its int32 element at byte 8.
    "base_past_end"   offset 6: its int32 ends at byte 10.

Regenerate with:  python3 gen_compound_member_past_end.py  (from this dir);
check another libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import os
import struct
import sys

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_null_message_write_back.py")).read()
exec(src[:src.index("OPENED = ")])

OUT = "compound_member_past_end.h5"
NAMES = ["array_past_end", "base_past_end"]


def build():
    with h5py.File(OUT, "w", libver="earliest") as f:
        for n in NAMES:
            d = f.create_dataset(n, data=np.arange(4, dtype="<i4"))
            d.attrs["x"] = np.zeros((), dtype=[("a", "<i4"), ("b", "<i4")])
            d.attrs["good"] = np.int32(7)
        addrs = {n: h5py.h5g.get_objinfo(f.id, n.encode()).objno[0] for n in NAMES}
    b = bytearray(open(OUT, "rb").read())
    for n in NAMES:
        cs, v2 = chunks(b, addrs[n])
        assert not v2
        hit = [at + 8 for c in cs for at, t, size in messages(b, c, v2)
               if t == 0x0C and b[at + 16:at + 18] == b"x\x00"]
        assert len(hit) == 1, (n, hit)
        dt = hit[0] + 16
        assert (b[dt] & 0x0F, b[dt] >> 4) == (6, 1), (n, hex(b[dt]))
        # member: name padded to 8, offset (4), arrayness (28), int32 (12)
        m1 = dt + 8 + 52
        assert b[m1:m1 + 2] == b"b\x00", n
        if n == "array_past_end":
            arr = m1 + 12
            b[arr] = 1
            struct.pack_into("<I", b, arr + 12, 2)
        else:
            struct.pack_into("<I", b, m1 + 8, 6)
    open(OUT, "wb").write(b)


def outcome(fn):
    try:
        return fn()
    except Exception:
        return "error"


def check():
    with h5py.File(OUT, "r") as f:
        for n in NAMES:
            a = f[n].attrs
            got = (outcome(lambda: int(a["good"])), outcome(lambda: sorted(a)))
            want = (7, ["good", "x"]) if n == "array_past_end" else ("error", "error")
            assert got == want, (h5py.version.hdf5_version, n, got)


if sys.argv[1:] != ["check"]:
    build()
check()

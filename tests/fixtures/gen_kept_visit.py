#!/usr/bin/env python3
"""Generate the fixtures of `tests/kept_visit.rs`: groups a write session's
reopen keeps by their bytes.

  kept_visit.h5   : libver earliest. Group "K" with attribute "zq" of
                    version 9, holding "w", datasets "n00".."n23" whose
                    root key 3 names "n05" instead of "n11" (as in
                    gen_btree_keys.py), so `H5Ovisit` fails inside what the
                    session keeps; "x" int64[1].
  kept_listing.h5 : libver earliest. Group "K" as above, holding "d"
                    int64[2], "t" a committed int16 and "sub" holding "y"
                    int64[1]; "x" int64[1].

Prints how libhdf5 visits each file and looks up two names of "K/w".

Regenerate with:  python3 gen_kept_visit.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import struct
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_btree_keys import misdirect  # noqa: E402

NAME = "kept_visit.h5"
LISTING = "kept_listing.h5"


def v1_messages(b, oh):
    """(type, body offset) of each message of the v1 header at `oh`, its
    continuation chunks included."""
    size = int.from_bytes(b[oh + 8:oh + 12], "little")
    chunks, out = [(oh + 16, oh + 16 + size)], []
    while chunks:
        p, end = chunks.pop(0)
        while p + 8 <= end:
            t, sz = struct.unpack("<HH", b[p:p + 4])
            out.append((t, p + 8))
            if t == 0x10:
                ca, cl = struct.unpack("<QQ", b[p + 8:p + 24])
                chunks.append((ca, ca + cl))
            p += 8 + sz
    return out


def break_attribute(b, oh):
    (at,) = [at for t, at in v1_messages(b, oh) if t == 0x0C]
    assert b[at] == 1, b[at]
    b[at] = 9


def main():
    with h5py.File(NAME, "w", libver="earliest") as f:
        k = f.create_group("K")
        k.attrs["zq"] = np.int32(1)
        w = k.create_group("w")
        for i in range(24):
            w[f"n{i:02}"] = np.arange(1)
        f["x"] = np.arange(1)
        koh = h5py.h5o.get_info(f.id, b"K").addr
        woh = h5py.h5o.get_info(f.id, b"K/w").addr
    b = bytearray(open(NAME, "rb").read())
    misdirect(b, woh)
    break_attribute(b, koh)
    open(NAME, "wb").write(b)

    with h5py.File(LISTING, "w", libver="earliest") as f:
        k = f.create_group("K")
        k.attrs["zq"] = np.int32(1)
        k["d"] = np.arange(2)
        k["t"] = np.dtype("<i2")
        k.create_group("sub")["y"] = np.arange(1)
        f["x"] = np.arange(1)
        koh = h5py.h5o.get_info(f.id, b"K").addr
    b = bytearray(open(LISTING, "rb").read())
    break_attribute(b, koh)
    open(LISTING, "wb").write(b)
    report(NAME)
    report(LISTING)


def report(path):
    with h5py.File(path, "r") as f:
        if "w" in f["K"]:
            w = f["K/w"]
            print(h5py.version.hdf5_version, {n: w.id.links.exists(n) for n in (b"n07", b"n08")})
        try:
            seen = []
            h5py.h5o.visit(f.id, lambda n: seen.append(n.decode()))
            print(h5py.version.hdf5_version, path, "visit", seen)
        except Exception as e:
            print(h5py.version.hdf5_version, path, "visit", type(e).__name__, e)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1])
    else:
        main()

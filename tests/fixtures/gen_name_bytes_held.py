#!/usr/bin/env python3
"""Generate the fixtures of `tests/name_bytes_delete.rs` that hold objects
named in UTF-8 in one group and not in UTF-8 in another:

  name_bytes_held.h5        : libver earliest, so every group is a symbol table
  name_bytes_held_latest.h5 : libver latest, every group compact
  each holding:
    d          int64[2], [0, 1]
    t          committed int32
    k          group holding "x", int64[2], [0, 1]
    m          int64[2], [0, 1]
    h          group holding y\\xe9 -> d, t\\xe9 -> t, g\\xe9 -> k
    h2         group holding n\\xe9 -> m

Prints each object's link count by every name it has.

Regenerate with:  python3 gen_name_bytes_held.py  (from this dir); with file
arguments it only prints those files' answers. Requires h5py (libhdf5).
"""
import sys

import h5py
import numpy as np

FILES = {
    "name_bytes_held.h5": "earliest",
    "name_bytes_held_latest.h5": "latest",
}
NAMES = [b"d", b"t", b"k", b"k/x", b"m", b"h/y\xe9", b"h/t\xe9", b"h/g\xe9", b"h2/n\xe9"]


def make(name, libver):
    with h5py.File(name, "w", libver=libver) as f:
        f["d"] = np.arange(2)
        f["t"] = np.dtype("<i4")
        f.create_group("k")["x"] = np.arange(2)
        f["m"] = np.arange(2)
        h = f.create_group("h")
        h.id.links.create_hard(b"y\xe9", f.id, b"d")
        h.id.links.create_hard(b"t\xe9", f.id, b"t")
        h.id.links.create_hard(b"g\xe9", f.id, b"k")
        h2 = f.create_group("h2")
        h2.id.links.create_hard(b"n\xe9", f.id, b"m")


def report(name):
    with h5py.File(name, "r") as f:
        print(h5py.version.hdf5_version, name)
        for n in NAMES:
            info = h5py.h5o.get_info(f.id, n)
            print("  ", n, "rc", info.rc, "addr", info.addr)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for path in sys.argv[1:]:
            report(path)
    else:
        for name, libver in FILES.items():
            make(name, libver)
            report(name)

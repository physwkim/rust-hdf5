#!/usr/bin/env python3
"""Generate the fixtures of `tests/name_bytes_delete.rs` whose groups hold a
link back to their own parent, each kept from the root by a link not named
in UTF-8:

  name_bytes_cycle.h5        : libver earliest, so every group is a symbol table
  name_bytes_cycle_latest.h5 : libver latest, every group compact
  each holding:
    a/p        group holding "z", int64[2], [0, 1], and "g"
    a/p/g      group holding "x", int64[2], [0, 1], and "up" -> a/p
    b/q        group holding "z", int64[2], [0, 1], and "r"
    b/q/r      group holding "y", int64[2], [0, 1], and q\\xfe -> b/q
    k          group holding g\\xff -> a/p/g and r\\xfd -> b/q/r

Prints, after deleting "a/p/z" and "a", then "b/q/z" and "b", the links of
the group each cycle leaves: libhdf5 frees "a" and "b" alone, and "p" and
"q", still named by "up" and q\\xfe, keep their links to "g" and "r"
(`H5O_link_delete` lowers a link's target only as the header holding it is
deleted, H5Olink.c:598 at eeba6ab8).

Regenerate with:  python3 gen_name_bytes_cycle.py  (from this dir); with file
arguments it only prints those files' answers. Requires h5py (libhdf5).
"""
import shutil
import sys

import h5py
import numpy as np

FILES = {
    "name_bytes_cycle.h5": "earliest",
    "name_bytes_cycle_latest.h5": "latest",
}


def make(name, libver):
    with h5py.File(name, "w", libver=libver) as f:
        g = f.create_group("a/p/g")
        g["x"] = np.arange(2)
        g["up"] = f["a/p"]
        f["a/p/z"] = np.arange(2)
        r = f.create_group("b/q/r")
        r["y"] = np.arange(2)
        r.id.links.create_hard(b"q\xfe", f.id, b"b/q")
        f["b/q/z"] = np.arange(2)
        k = f.create_group("k")
        k.id.links.create_hard(b"g\xff", f.id, b"a/p/g")
        k.id.links.create_hard(b"r\xfd", f.id, b"b/q/r")


def links(f, path):
    return sorted(h5py.h5g.open(f.id, path).__iter__())


def report(name):
    probe = name.replace(".h5", "_probe.h5")
    shutil.copy(name, probe)
    with h5py.File(probe, "r+") as f:
        print(h5py.version.hdf5_version, name)
        for ops, kept in [((b"a/p/z", b"a"), b"k/g\xff/up"),
                          ((b"b/q/z", b"b"), b"k/r\xfd/q\xfe")]:
            for op in ops:
                del f[op]
            print("   del", *ops, kept, "links", links(f, kept))
    import os
    os.remove(probe)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for path in sys.argv[1:]:
            report(path)
    else:
        for name, libver in FILES.items():
            make(name, libver)
            report(name)

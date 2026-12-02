#!/usr/bin/env python3
"""Generate the fixture of `tests/clean_dense_links.rs`: a file whose groups
hold their links in dense storage, which an r+ session that does not change
a group's links must leave where it is.

  clean_dense_links.h5 : libver v108. root holding "r0".."r9", group "g"
                         holding "x00".."x11", group "t" tracking creation
                         order holding "y00".."y11" (all three dense, "t"
                         with a creation-order index), group "c" holding "a".

libhdf5 1.14.6 and 2.0 leave it byte for byte as it was after an r+ session
that changes nothing, and agree on each change below, which this script
replays and checks:

  dataset "c/new" created : bytes 48..14852 (the root, "g" and "t" with
                            their dense storage) untouched.
  attribute on "g"        : "g" still names heap 8343, name index 8489, and
                            bytes 8343..9925 (that storage) are untouched.

Regenerate with:  python3 gen_clean_dense_links.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil

import h5py
import numpy as np

NAME = "clean_dense_links.h5"


def u(b, o, n=8):
    return int.from_bytes(b[o:o + n], "little")


def link_info(b, a):
    """(heap, name index, creation-order index) of the v2 header at `a`."""
    assert b[a:a + 4] == b"OHDR"
    flags = b[a + 5]
    p = a + 6 + (16 if flags & 0x20 else 0) + (4 if flags & 0x10 else 0)
    width = 1 << (flags & 3)
    end = p + width + u(b, p, width)
    p += width
    while p + 4 <= end - 4:
        t, size = b[p], u(b, p + 1, 2)
        q = p + 4 + (2 if flags & 0x04 else 0)
        if t == 0x02:
            fl = b[q + 1]
            r = q + 2 + (8 if fl & 1 else 0)
            return u(b, r), u(b, r + 8), (u(b, r + 16) if fl & 2 else None)
        p = q + size
    raise SystemExit(f"no link info message at {a}")


def replay(change):
    shutil.copy(NAME, "tmp.h5")
    with h5py.File("tmp.h5", "r+") as f:
        change(f)
    b = open("tmp.h5", "rb").read()
    os.remove("tmp.h5")
    return b


with h5py.File(NAME, "w", libver=("v108", "v108")) as f:
    for i in range(10):
        f.create_dataset(f"r{i}", data=np.arange(2))
    g = f.create_group("g")
    for i in range(12):
        g.create_dataset(f"x{i:02}", data=np.arange(2))
    t = f.create_group("t", track_order=True)
    for i in range(12):
        t.create_dataset(f"y{i:02}", data=np.arange(2))
    f.create_group("c").create_dataset("a", data=np.arange(2))

before = open(NAME, "rb").read()
with h5py.File(NAME, "r") as f:
    addrs = [h5py.h5o.get_info(f[n].id).addr for n in ("/", "g", "t", "c")]
assert addrs == [48, 5800, 9925, 14852], addrs
assert link_info(before, 48) == (1868, 4900, None)
assert link_info(before, 5800) == (8343, 8489, None)
assert link_info(before, 9925) == (12720, 12866, 12904)

assert replay(lambda f: None) == before

b = replay(lambda f: f.create_dataset("c/new", data=np.arange(3)))
assert b[48:14852] == before[48:14852]

b = replay(lambda f: f["g"].attrs.__setitem__("q", 5))
assert link_info(b, 5800) == (8343, 8489, None)
assert b[8343:9925] == before[8343:9925]

print(f"{h5py.version.hdf5_version}: generated {NAME}")

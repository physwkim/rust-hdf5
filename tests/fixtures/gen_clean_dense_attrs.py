#!/usr/bin/env python3
"""Generate the fixture of `tests/clean_dense_attrs.rs`: a file whose objects
hold their attributes in dense storage, which an r+ session that does not
change an object's attributes must leave where it is.

  clean_dense_attrs.h5 : libver v108. root with attributes "r0".."r9"; group
                         "g" holding dataset "x", with attributes
                         "a00".."a09"; group "t" tracking creation order,
                         with attributes "b00".."b09"; dataset "d" with
                         attributes "c00".."c09" (all four dense, "t" with a
                         creation-order index); group "c" with attribute
                         "only".

libhdf5 1.14.6 and 2.0 leave it byte for byte as it was after an r+ session
that changes nothing, and keep every dense storage address on each change
below, which this script replays and checks:

  attribute on "c"  : bytes 48..7429 (everything before c's header) untouched.
  dataset "g/y"     : bytes 1339..11737 (all but g's header chunk) untouched.

Regenerate with:  python3 gen_clean_dense_attrs.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil

import h5py
import numpy as np

NAME = "clean_dense_attrs.h5"
HEADERS = {"/": 48, "g": 1208, "t": 4096, "d": 6303}
STORAGE = {
    "/": (430, 576, None),
    "g": (4419, 1980, None),
    "t": (1778, 1924, 5159),
    "d": (1607, 6797, None),
}


def u(b, o, n=8):
    return int.from_bytes(b[o:o + n], "little")


def attr_info(b, a):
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
        if t == 0x15:
            fl = b[q + 1]
            r = q + 2 + (2 if fl & 1 else 0)
            return u(b, r), u(b, r + 8), (u(b, r + 16) if fl & 2 else None)
        p = q + size
    raise SystemExit(f"no attribute info message at {a}")


def replay(change):
    shutil.copy(NAME, "tmp.h5")
    with h5py.File("tmp.h5", "r+") as f:
        change(f)
    b = open("tmp.h5", "rb").read()
    os.remove("tmp.h5")
    for n, a in HEADERS.items():
        assert attr_info(b, a) == STORAGE[n], (n, attr_info(b, a))
    return b


with h5py.File(NAME, "w", libver=("v108", "v108")) as f:
    for i in range(10):
        f.attrs[f"r{i}"] = i
    g = f.create_group("g")
    g.create_dataset("x", data=np.arange(2))
    for i in range(10):
        g.attrs[f"a{i:02}"] = np.arange(i + 1)
    t = f.create_group("t", track_order=True)
    for i in range(10):
        t.attrs[f"b{i:02}"] = i
    d = f.create_dataset("d", data=np.arange(4))
    for i in range(10):
        d.attrs[f"c{i:02}"] = float(i)
    f.create_group("c").attrs["only"] = 1

before = open(NAME, "rb").read()
with h5py.File(NAME, "r") as f:
    for n, a in HEADERS.items():
        assert h5py.h5o.get_info(f[n].id).addr == a, n
for n, a in HEADERS.items():
    assert attr_info(before, a) == STORAGE[n], n

assert replay(lambda f: None) == before
b = replay(lambda f: f["c"].attrs.__setitem__("more", 2))
assert b[48:7429] == before[48:7429]
b = replay(lambda f: f["g"].create_dataset("y", data=np.arange(2)))
assert b[1339:len(before)] == before[1339:]
replay(lambda f: f["g"].attrs.__setitem__("zz", 5))
replay(lambda f: f["t"].attrs.__setitem__("bnew", 1))
replay(lambda f: f["d"].attrs.__setitem__("c03", 33.0))

print(f"{h5py.version.hdf5_version}: generated {NAME}")

#!/usr/bin/env python3
"""Generate the fixture of `tests/count_marks.rs`: objects whose link count
a session changes.

  count_marks.h5 (libver latest):
    "d", "e"  int32[3]
    "g"       a group
    "t"       a committed float64, shared by
    "s"       float64[2] of type "t", and
    "a"       a group whose attribute "x" has type "t"
  so "t" records a count of 3.

libhdf5 1.14.6 and 2.0 mark an object's header dirty at each change of its
count (`H5O__link_oh`, H5Oint.c:816 at eeba6ab8). This script replays each
of the test's sessions on its own copy and checks the counts libhdf5 then
reads:
  a second name for "d" and "g"        d 2, g 2
  "s" deleted                          t 2
  "a" deleted                          t 2
  "t"'s name deleted                   t 2 (read through "s")
  "a"'s attribute "x" set to a float   t 2
  a second name for "e", then removed  e 1

Regenerate with:  python3 gen_count_marks.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil

import h5py
import numpy as np

OUT = "count_marks.h5"

with h5py.File(OUT, "w", libver="latest") as f:
    f.create_dataset("d", data=[1, 2, 3], dtype="<i4")
    f.create_dataset("e", data=[4, 5, 6], dtype="<i4")
    f.create_group("g")
    f["t"] = np.dtype("<f8")
    f.create_dataset("s", shape=(2,), dtype=f["t"])
    f.create_group("a").attrs.create("x", 1.0, dtype=f["t"])

with h5py.File(OUT, "r") as f:
    assert h5py.h5o.get_info(f["t"].id).rc == 3


def rc(f, name):
    obj = f["s"].id.get_type() if name == "t" and "t" not in f else f[name].id
    return h5py.h5o.get_info(obj).rc


def linked(f):
    f["hd"] = f["d"]
    f["hg"] = f["g"]


def relinked(f):
    f["he"] = f["e"]
    del f["he"]


def replaced(f):
    f["a"].attrs["x"] = 2.0


SESSIONS = [
    (linked, {"d": 2, "g": 2}),
    (lambda f: f.__delitem__("s"), {"t": 2}),
    (lambda f: f.__delitem__("a"), {"t": 2}),
    (lambda f: f.__delitem__("t"), {"t": 2}),
    (replaced, {"t": 2}),
    (relinked, {"e": 1}),
]
for change, counts in SESSIONS:
    shutil.copy(OUT, "tmp.h5")
    with h5py.File("tmp.h5", "r+") as f:
        change(f)
    with h5py.File("tmp.h5", "r") as f:
        assert {n: rc(f, n) for n in counts} == counts, counts
    os.remove("tmp.h5")

print(f"{h5py.version.hdf5_version}: generated {OUT}")

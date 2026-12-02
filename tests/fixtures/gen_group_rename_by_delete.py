#!/usr/bin/env python3
"""Generate the fixtures of `tests/group_rename_by_delete.rs`: a group named
by two links whose subtree holds a hard link to a group the root names too,
with enough root links that the root's are dense in the latest format.

  group_rename_by_delete_v1.h5 (libver earliest), _v2.h5 (libver latest):
    plain              int32 0..3
    in_kept, in_kept2  one group, two hard links, holding "d" (int32 0..3),
                       "alias" (a hard link to "plain"), "soft" (-> /plain),
                       "kid" (a hard link to the group "kid"), "t" (a
                       committed int16) and "sub" (a group with attribute
                       "a" = 5 holding "x", int32 0..1)
    kid                a group with attribute "k" = 1
    z0 .. z9           int32 scalars

Regenerate with:  python3 gen_group_rename_by_delete.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py
import numpy as np

for libver, out in [("earliest", "group_rename_by_delete_v1.h5"),
                    ("latest", "group_rename_by_delete_v2.h5")]:
    with h5py.File(out, "w", libver=libver) as f:
        f["plain"] = np.arange(4, dtype="<i4")
        g = f.create_group("in_kept")
        g["d"] = np.arange(4, dtype="<i4")
        g["alias"] = f["plain"]
        g["soft"] = h5py.SoftLink("/plain")
        f["in_kept2"] = g
        kid = f.create_group("kid")
        kid.attrs["k"] = 1
        g["kid"] = kid
        f["t0"] = np.dtype("<i2")
        g["t"] = f["t0"]
        del f["t0"]
        sub = g.create_group("sub")
        sub.attrs["a"] = 5
        sub["x"] = np.arange(2, dtype="<i4")
        for i in range(10):
            f["z%d" % i] = np.int32(i)

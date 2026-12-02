#!/usr/bin/env python3
"""Generate the fixtures of `tests/visit_once.rs`: objects with more than one
hard link, which `H5Ovisit` lists once, at the first path its walk meets.

  visit_once.h5      : libver latest. At the root, in creation order:
                       "g" (holding "in", "d2", a hard link to "/d", and a
                       committed datatype "t"), "d", "a" (a hard link to
                       "g"), "self" (a hard link to the root), "s" (a soft
                       link to "/d"), "tr" (tracking creation order: "z",
                       "y", a hard link to "/g/in", and "x") and "dn" (dense:
                       twelve datasets "f00".."f11" with "u", a hard link to
                       "/g/t", and "v", a hard link to "/tr").
  visit_once_stab.h5 : libver earliest. "g" (holding "x"), "b", "c" (a hard
                       link to "b") and "a" (a hard link to "g").

Prints, per file and per libhdf5 index, the paths `H5Ovisit` reports.

Regenerate with:  python3 gen_visit_once.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py
import numpy as np

LATEST = "visit_once.h5"
EARLIEST = "visit_once_stab.h5"


def main():
    with h5py.File(LATEST, "w", libver="latest") as f:
        g = f.create_group("g")
        g["in"] = np.arange(2)
        f["d"] = np.arange(3)
        g["d2"] = f["d"]
        g["t"] = np.dtype("<i4")
        f["a"] = g
        f["self"] = f
        f["s"] = h5py.SoftLink("/d")
        tr = f.create_group("tr", track_order=True)
        tr["z"] = np.arange(1)
        tr["y"] = g["in"]
        tr["x"] = np.arange(1)
        dn = f.create_group("dn")
        for i in [7, 3, 11, 0, 9, 5, 1, 10, 2, 8, 4, 6]:
            dn[f"f{i:02}"] = np.arange(1)
        dn["u"] = g["t"]
        dn["v"] = tr
    with h5py.File(EARLIEST, "w") as f:
        f.create_group("g")["x"] = np.arange(1)
        f["b"] = np.arange(1)
        f["c"] = f["b"]
        f["a"] = f["g"]
    for path in [LATEST, EARLIEST]:
        with h5py.File(path, "r") as f:
            for index in [h5py.h5.INDEX_NAME, h5py.h5.INDEX_CRT_ORDER]:
                seen = []
                h5py.h5o.visit(f.id, lambda p, info: seen.append((p.decode(), info.type)),
                               idx_type=index, info=True)
                print(path, index, seen)


if __name__ == "__main__":
    main()

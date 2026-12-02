#!/usr/bin/env python3
"""Generate the fixtures of `tests/chunk_index_choice.rs`: the chunk index
and layout version libhdf5 gives a new chunked dataset at each low bound
(H5D__chunk_construct, H5Dchunk.c:936-1046 at eeba6ab8).

  chunk_index_choice_<bound>.h5, for bound in v110, earliest, v108 and,
  under libhdf5 2.0 only, v200:
    "five", "one", "empty": UTF-8 variable-length strings of fixed shape
      (5,), (2,) and (0,), chunk (2,), deflate 6 -- a fixed array, a single
      chunk and a fixed array at v110 and above, a version-1 B-tree below.
    "app", "app_z": the strings a, bb, c, dd, e in shape (5,) with an
      unlimited maximum, chunk (2,); "app_z" through deflate 6 -- an
      extensible array at v110 and above, a version-1 B-tree below.
  chunk_index_choice_v110.h5 also holds "grid" and "grid_z": i32 of shape
    (2, 3) in one chunk (2, 3), "grid_z" through deflate 6 -- a single chunk.

Run with h5py on libhdf5 2.0 first (it alone writes the v200 file), then
on 1.14.6:  python3 gen_chunk_index_choice.py  (from this dir)
"""
import h5py
import numpy as np

STRINGS = ["a", "bb", "c", "dd", "e"]
VSTR = h5py.h5t.py_create(h5py.string_dtype("utf-8"), logical=True)
BOUNDS = ["v110", "earliest", "v108"]
if h5py.version.hdf5_version_tuple >= (2, 0, 0):
    BOUNDS.append("v200")


def create(f, name, tid, shape, chunk, maxshape=None, deflate=False):
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_chunk(chunk)
    if deflate:
        dcpl.set_deflate(6)
    space = h5py.h5s.create_simple(shape, maxshape)
    h5py.h5d.create(f.id, name.encode(), tid, space, dcpl=dcpl)
    return f[name]


for bound in BOUNDS:
    with h5py.File(f"chunk_index_choice_{bound}.h5", "w", libver=bound) as f:
        for name, n in [("five", 5), ("one", 2), ("empty", 0)]:
            d = create(f, name, VSTR, (n,), (2,), deflate=True)
            if n:
                d[...] = STRINGS[:n]
        for name, z in [("app", False), ("app_z", True)]:
            d = create(f, name, VSTR, (0,), (2,), (h5py.h5s.UNLIMITED,), z)
            d.resize((5,))
            d[...] = STRINGS
        if bound == "v110":
            grid = np.arange(6, dtype="<i4").reshape(2, 3)
            for name, z in [("grid", False), ("grid_z", True)]:
                create(f, name, h5py.h5t.STD_I32LE, (2, 3), (2, 3), deflate=z)[...] = grid
    print(h5py.version.hdf5_version, bound, "written")

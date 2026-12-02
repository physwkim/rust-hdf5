#!/usr/bin/env python3
"""Generate the fixture of `tests/virtual_min_dims_read.rs`: virtual
datasets unlimited in two dimensions, where a mapping unlimited in one
dimension bounds the other. `H5D_virtual_update_min_dims` counts every
dimension of a hyperslab virtual selection but its unlimited one
(H5Dvirtual.c:363-374 at eeba6ab8), and `H5D__virtual_set_extent_unlim`
raises a resolved dimension to that minimum (:2215-2216).

  virtual_min_dims_read.h5 : made by libhdf5 1.14.6 (2.0.0 encodes a VDS
      heap block 1.14.6 cannot read), libver latest.
      "a"    int32 (2, 6) of max (unlimited, 6), 0..11
      "b"    int32 (1, 2) of max (1, unlimited), [100, 101]
      "c"    int32 (0, 6) of max (unlimited, 6)
      "cols" int32 (1, 6) of max (unlimited, unlimited): every row of "a"
             onto columns 0..5, rows unlimited; then the columns of "b"
             onto row 0, columns unlimited from 0. Both versions read
             (2, 6): column 5 of the first mapping holds dimension 1 at 6
             though "b" gives it 2.
      "rows" int32 (3, 6) of max (unlimited, unlimited): every row of "c"
             (none) onto columns 0..5; then the columns of "b" onto row 2.
             Both versions read (3, 6): row 2 of the second mapping holds
             dimension 0 at 3 though "c" gives it 0.

Regenerate with:  python3 gen_virtual_min_dims_read.py  (from this dir),
under libhdf5 1.14.6.
Requires h5py (libhdf5), numpy.
"""
import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t

U = h5s.UNLIMITED
NAME = "virtual_min_dims_read.h5"


def hyperslab(dims, maxdims, start, count, block):
    s = h5s.create_simple(dims, maxdims)
    s.select_hyperslab(start, count, (1, 1), block)
    return s


def vds(f, name, maps, dims):
    dcpl = h5p.create(h5p.DATASET_CREATE)
    for v, src, s in maps:
        dcpl.set_virtual(v, b".", src, s)
    h5d.create(f.id, name, h5t.STD_I32LE, h5s.create_simple(dims, (U, U)), dcpl=dcpl)


with h5py.File(NAME, "w", libver="latest") as f:
    f.create_dataset("a", data=np.arange(12, dtype="<i4").reshape(2, 6),
                     maxshape=(None, 6), chunks=(1, 6))
    f.create_dataset("b", data=np.array([[100, 101]], dtype="<i4"),
                     maxshape=(1, None), chunks=(1, 2))
    f.create_dataset("c", data=np.zeros((0, 6), dtype="<i4"),
                     maxshape=(None, 6), chunks=(1, 6))
    rows_of = lambda src_dims: hyperslab(src_dims, (U, 6), (0, 0), (U, 1), (1, 6))
    cols_of_b = hyperslab((1, 2), (1, U), (0, 0), (1, U), (1, 1))
    vds(f, b"cols", [
        (hyperslab((1, 6), (U, U), (0, 0), (U, 1), (1, 6)), b"a", rows_of((2, 6))),
        (hyperslab((1, 1), (U, U), (0, 0), (1, U), (1, 1)), b"b", cols_of_b),
    ], (1, 6))
    vds(f, b"rows", [
        (hyperslab((1, 6), (U, U), (0, 0), (U, 1), (1, 6)), b"c", rows_of((0, 6))),
        (hyperslab((3, 1), (U, U), (2, 0), (1, U), (1, 1)), b"b", cols_of_b),
    ], (3, 6))

with h5py.File(NAME, "r") as f:
    for name in ("cols", "rows"):
        print(h5py.version.hdf5_version, name, f[name].shape, f[name][()].tolist())

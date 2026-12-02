#!/usr/bin/env python3
"""Generate the fixtures of `tests/region_selection_bounds.rs`.

  region_selection_bounds_<bound>.h5, for bound in earliest, v110, v112:
    "t": int32 0..8.
    "r1": H5R_DATASET_REGION references over "t" (h5py), and
    "r2": H5R_DATASET_REGION2 ones (H5Rcreate_region, through ctypes),
    one per selection of CASES, in order.
    "v": a virtual dataset of shape (8,) whose elements 0, 2, 4, 6 map all
      of "/s" in "src.h5" (which need not exist).

H5Rcreate takes a selection whatever the target's extent: one past it, of
another rank, or unlimited is stored, and fails only where it is
dereferenced or read. The selection is serialized at the version and width
H5S__hyper_get_version_enc_size and H5S__point_get_version_enc_size pick for
the file's low bound (H5Shyper.c, H5Spoint.c at eeba6ab8); so are a
virtual dataset's mappings (H5Dvirtual.c:463). An H5R_DATASET_REGION2 blob
keeps the size H5Rcreate_region gave it under the default bound
(H5Rint.c:240-242) and leaves the bytes past the selection unspecified.

Run with h5py on libhdf5 2.0 first, then on 1.14.6 (whose files are kept):
  python3 gen_region_selection_bounds.py  (from this dir)
"""
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import h5py
import numpy as np

from region_refs import blobs, dereference, vds_block, write_std_regions

U = h5py.h5s.UNLIMITED
BOUNDS = ["earliest", "v110", "v112"]


def hyperslab(shape, start, stride, count, block):
    s = h5py.h5s.create_simple(shape)
    s.select_hyperslab(start, count, stride=stride, block=block)
    return s


def points(shape, coords):
    s = h5py.h5s.create_simple(shape)
    s.select_elements(np.array(coords, dtype="u8"))
    return s


CASES = {
    "past": lambda: hyperslab((8,), (6,), (1,), (1,), (4,)),
    "huge": lambda: hyperslab((8,), (0,), (1,), (1 << 40,), (1,)),
    "rank": lambda: hyperslab((4, 4), (1, 1), (2, 1), (2, 1), (1, 3)),
    "unlim": lambda: hyperslab((8,), (1,), (3,), (U,), (2,)),
    "every": lambda: hyperslab((8,), (0,), (2,), (4,), (1,)),
    "pts_past": lambda: points((8,), [(9,), (2,)]),
    "pts_huge": lambda: points((8,), [(1 << 33,)]),
    "none": lambda: hyperslab((8,), (0,), (1,), (0,), (1,)),
}

for bound in BOUNDS:
    name = f"region_selection_bounds_{bound}.h5"
    with h5py.File(name, "w", libver=bound) as f:
        t = f.create_dataset("t", data=np.arange(8, dtype="<i4"))
        r1 = f.create_dataset("r1", (len(CASES),), dtype=h5py.regionref_dtype)
        for i, make in enumerate(CASES.values()):
            r1[i] = h5py.h5r.create(t.id, b".", h5py.h5r.DATASET_REGION, make())
        write_std_regions(f, "r2", "t", [make() for make in CASES.values()])
        layout = h5py.VirtualLayout(shape=(8,), dtype="<i4")
        layout[0:8:2] = h5py.VirtualSource("src.h5", "/s", shape=(4,))
        f.create_virtual_dataset("v", layout)
    for ds in ["r1", "r2"]:
        for case, blob, seen in zip(CASES, blobs(name, ds), dereference(name, "t", ds)):
            print(h5py.version.hdf5_version, bound, ds, case, blob, seen)
    print(h5py.version.hdf5_version, bound, "v", vds_block(name, "v"))

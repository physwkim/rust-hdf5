#!/usr/bin/env python3
"""Generate the libhdf5 twins of `tests/chunk_opts_create.rs`: datasets created
with H5Pset_chunk_opts(H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS), never written,
at low bounds earliest, v110 and latest (high bound latest).

  chunk_opts_twin_<bound>.h5 : int32 10x7 in 4x3 chunks unless noted,
      "ea"       maxshape (None, 7), deflate      extensible array
      "ea_n"     maxshape (None, 7)               extensible array
      "bt2"      maxshape (None, None), deflate   v2 B-tree
      "fa"       fixed, deflate                   fixed array
      "fa_n"     fixed                            fixed array
      "single"   4x3 in one chunk, deflate        single chunk, flags 0x03
      "single_n" 4x3 in one chunk                 single chunk, flags 0x00
      "implicit" fixed, early allocation          implicit
  <bound> is earliest, v110 and latest_1_14 from libhdf5 1.14.6, and
  latest_2_0 from libhdf5 2.0, whose latest row stores a filtered layout at
  version 5.

h5py has no set_chunk_opts, so it is called through ctypes on the libhdf5
h5py itself loaded.

Regenerate with each h5py:  python3 gen_chunk_opts_twins.py  (from this dir)
"""
import ctypes
import os
import sys

import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layout_messages import layout  # noqa: E402

H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS = 0x0002
U = h5py.h5s.UNLIMITED
DATASETS = [  # name, shape, maxshape, chunks, deflate, early
    ("ea", (10, 7), (U, 7), (4, 3), True, False),
    ("ea_n", (10, 7), (U, 7), (4, 3), False, False),
    ("bt2", (10, 7), (U, U), (4, 3), True, False),
    ("fa", (10, 7), (10, 7), (4, 3), True, False),
    ("fa_n", (10, 7), (10, 7), (4, 3), False, False),
    ("single", (4, 3), (4, 3), (4, 3), True, False),
    ("single_n", (4, 3), (4, 3), (4, 3), False, False),
    ("implicit", (10, 7), (10, 7), (4, 3), False, True),
]
# Layout version, class, flags, then after the dimensions the index type.
EXPECT = {
    "ea": (0x01, 4), "ea_n": (0x01, 4), "bt2": (0x01, 5), "fa": (0x01, 3),
    "fa_n": (0x01, 3), "single": (0x03, 1), "single_n": (0x00, 1),
    "implicit": (0x01, 2),
}


def libhdf5():
    path = next(line.split()[-1] for line in open("/proc/self/maps")
                if "libhdf5" in line and "libhdf5_hl" not in line)
    lib = ctypes.CDLL(path)
    lib.H5Pset_chunk_opts.argtypes = [ctypes.c_int64, ctypes.c_uint]
    return lib


LIB = libhdf5()
V2 = h5py.version.hdf5_version.startswith("2.")
BOUNDS = [("latest_2_0", "latest")] if V2 else [
    ("earliest", "earliest"), ("v110", "v110"), ("latest_1_14", "latest")]

for label, low in BOUNDS:
    name = f"chunk_opts_twin_{label}.h5"
    with h5py.File(name, "w", libver=(low, "latest")) as f:
        for ds, shape, maxshape, chunks, deflate, early in DATASETS:
            dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            dcpl.set_chunk(chunks)
            if deflate:
                dcpl.set_deflate(6)
            if early:
                dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
            assert LIB.H5Pset_chunk_opts(dcpl.id, H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS) >= 0
            space = h5py.h5s.create_simple(shape, maxshape)
            h5py.h5d.create(f.id, ds.encode(), h5py.h5t.STD_I32LE, space, dcpl=dcpl)
    for ds, _, _, _, deflate, _ in DATASETS:
        body = bytes.fromhex(layout(name, ds))
        version = 5 if label == "latest_2_0" and deflate else 4
        flags, index = EXPECT[ds]
        assert (body[0], body[1], body[2], body[5 + body[3] * body[4]]) == (
            version, 2, flags, index), (name, ds, body.hex())

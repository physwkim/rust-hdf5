#!/usr/bin/env python3
"""Generate the fixtures of `tests/reopened_chunk_index.rs`.

  reopened_chunk_index_base.h5: made with libver "earliest" (a version-0
    superblock), holding "a", int32 0..4.
  reopened_chunk_index.h5: the base reopened r+ with the default bounds,
    then given
    "q", "qz": UTF-8 variable-length strings, shape (0,) unlimited, chunk
      (4,), "qz" through deflate 6, then extended with "x", "yy";
    "c1": int32 (4,) of maximum (unlimited,), chunk (2,);
    "c2": int32 (2, 2) of maximum (unlimited, unlimited), chunk (1, 2);
    "cf": int32 (4,), chunk (2,).

Below the v1.10 bound every new chunked dataset takes the version-1
B-tree at layout version 3 (H5D__chunk_construct, H5Dchunk.c:936 at
eeba6ab8; H5D__layout_set_latest_indexing, H5Dlayout.c:316 at hdf5_1.14.6).

Run with h5py on libhdf5 2.0 first, then on 1.14.6 (whose files are kept):
  python3 gen_reopened_chunk_index.py  (from this dir)
"""
import shutil

import h5py
import numpy as np

BASE, NAME = "reopened_chunk_index_base.h5", "reopened_chunk_index.h5"
VSTR = h5py.string_dtype("utf-8")

with h5py.File(BASE, "w", libver="earliest") as f:
    f.create_dataset("a", data=np.arange(4, dtype="<i4"))
shutil.copy(BASE, NAME)

with h5py.File(NAME, "r+") as f:
    for name, z in [("q", None), ("qz", "gzip")]:
        d = f.create_dataset(name, (0,), VSTR, maxshape=(None,), chunks=(4,),
                             compression=z, compression_opts=6 if z else None)
        d.resize((2,))
        d[...] = ["x", "yy"]
    f.create_dataset("c1", data=np.arange(4, dtype="<i4"), maxshape=(None,), chunks=(2,))
    f.create_dataset("c2", data=np.arange(4, dtype="<i4").reshape(2, 2),
                     maxshape=(None, None), chunks=(1, 2))
    f.create_dataset("cf", data=np.arange(4, dtype="<i4"), chunks=(2,))
print(h5py.version.hdf5_version, "written")

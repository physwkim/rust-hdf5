#!/usr/bin/env python3
"""Generate the fixture of `tests/caller_error_text.rs`.

  caller_error_text.h5: "t", int32 0..8, contiguous.

A strided read whose count or block reaches past the extent is refused by
H5Dread's selection check, "selection + offset not within extent for file
dataspace" (H5VLnative_dataset.c:189 at eeba6ab8), in libhdf5 1.14.6 and 2.0.

Run with h5py on libhdf5 2.0 first, then on 1.14.6 (whose file is kept):
  python3 gen_caller_error_text.py  (from this dir)
"""
import h5py
import numpy as np

with h5py.File("caller_error_text.h5", "w", libver="v110") as f:
    f.create_dataset("t", data=np.arange(8, dtype="<i4"))
print(h5py.version.hdf5_version, "written")

#!/usr/bin/env python3
"""Generate the fixture of `tests/fill_value_after_storage.rs`: datasets
libhdf5 1.14.6 and 2.0 created and wrote, whose fill value was fixed at
H5Dcreate (H5Pset_fill_value is a creation property; nothing changes it
later).

  fill_value_after_storage.h5 :
      "frames"  int32 [1, 4] of max [inf, 4], chunk [1, 4], scaleoffset
                (H5Z_SO_INT, 0), holding [[0, 1, 2, 3]]
      "block"   int32 [4], contiguous, holding [0, 1, 2, 3]

Regenerate with:  python3 gen_fill_value_after_storage.py  (from this dir)
"""
import h5py
import numpy as np

NAME = "fill_value_after_storage.h5"
VALUES = np.arange(4, dtype="<i4")

with h5py.File(NAME, "w", libver="latest") as f:
    f.create_dataset(
        "frames", data=VALUES[None], maxshape=(None, 4), chunks=(1, 4), scaleoffset=0
    )
    f.create_dataset("block", data=VALUES)

with h5py.File(NAME, "r") as f:
    for name in ("frames", "block"):
        assert (f[name][()].ravel() == VALUES).all(), name

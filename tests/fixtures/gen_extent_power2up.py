#!/usr/bin/env python3
"""Generate `extent_power2up.h5` for `tests/extent_power2up.rs`.

"big" is a rank-1 chunked u8 dataset libhdf5 extended to 2^63 rows: a rank-1
extent is not asked for a power of 2 by H5D__set_extent, but every open asks
it of each dimension (H5D__cache_dataspace_info, H5Dint.c:637-641), so
libhdf5 1.14.6 and 2.0 refuse to open "big" with "unable to get the next
power of 2". "edge" is the same at 2^63 - 1 rows and opens; "n" is [5, 6].

Regenerate with:  python3 tests/fixtures/gen_extent_power2up.py  (from this
dir). Requires h5py (libhdf5).
"""
import h5py
import numpy as np

with h5py.File("extent_power2up.h5", "w", libver="latest") as f:
    for name, rows in (("big", 2**63), ("edge", 2**63 - 1)):
        d = f.create_dataset(name, shape=(4,), maxshape=(None,), chunks=(4,), dtype="u1")
        d[:] = [1, 2, 3, 4]
        d.resize((rows,))
    f.create_dataset("n", data=np.array([5, 6], dtype="u1"))
print("generated extent_power2up.h5")

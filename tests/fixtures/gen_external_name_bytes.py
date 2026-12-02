#!/usr/bin/env python3
"""Generate `external_name_bytes.h5` for `tests/external_name_bytes.rs`.

"e" is (4,) u8 [1, 2, 3, 4] stored in one external file whose name,
b"ext_\\xff.raw", is not UTF-8. libhdf5 keeps the name's bytes as the heap
holds them (H5O__efl_decode, H5Oefl.c:155-159) and opens the file by them.
The raw file is written beside the .h5 and deleted: the test writes its own.

Regenerate with:  python3 tests/fixtures/gen_external_name_bytes.py
(from this dir). Requires h5py (libhdf5).
"""
import os

import h5py
import numpy as np

NAME = b"ext_\xff.raw"
with h5py.File("external_name_bytes.h5", "w") as f:
    f.create_dataset("e", data=np.arange(1, 5, dtype="u1"), external=[(NAME, 0, 4)])
with open(NAME, "rb") as raw:
    assert raw.read() == bytes([1, 2, 3, 4])
os.remove(NAME)
print("generated external_name_bytes.h5")

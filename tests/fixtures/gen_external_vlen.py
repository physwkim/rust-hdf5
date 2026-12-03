#!/usr/bin/env python3
"""Generate `external_vlen.h5` for `tests/external_vlen.rs`.

"e" is (4,) variable-length strings stored in the external file "vl.bin"
(offset 0, 64 bytes), created and never written, so no external file exists.
This crate's builder cannot put variable-length data in external storage.

Regenerate with:  python3 tests/fixtures/gen_external_vlen.py  (from this dir)
Requires h5py (libhdf5).
"""
import os

import h5py

assert not os.path.exists("vl.bin")
with h5py.File("external_vlen.h5", "w") as f:
    f.create_dataset("e", shape=(4,), dtype=h5py.string_dtype(), external=[("vl.bin", 0, 64)])
assert not os.path.exists("vl.bin")
print("generated external_vlen.h5")

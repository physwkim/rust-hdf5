#!/usr/bin/env python3
"""Generate `zero_extent.h5` for `tests/zero_extent.rs`.

Two u8 datasets of shape (2**32, 2**32, 0), "contig" contiguous and
"chunked" chunked (1, 1, 1) and unlimited. libhdf5 accepts both: a zero
dimension makes the extent empty however large the others are.

Regenerate with:  python3 tests/fixtures/gen_zero_extent.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py

H = 2**32
with h5py.File("zero_extent.h5", "w") as f:
    f.create_dataset("contig", shape=(H, H, 0), dtype="u1")
    f.create_dataset("chunked", shape=(H, H, 0), dtype="u1", chunks=(1, 1, 1),
                     maxshape=(None, None, None))

with h5py.File("zero_extent.h5") as f:
    for name in ("contig", "chunked"):
        assert f[name].shape == (H, H, 0) and f[name].size == 0, name
print("generated zero_extent.h5")

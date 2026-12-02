#!/usr/bin/env python3
"""Generate `swmr_past_eof.h5` for `tests/swmr_past_eof.rs`.

"d" is (1024,) int32 holding 1..=1024 in four 256-element chunks, written
under SWMR; the file is then cut 512 bytes short, halfway into the last
chunk, so its superblock records an end past the file's last byte.

Regenerate with:  python3 tests/fixtures/gen_swmr_past_eof.py  (from this dir)
Requires h5py (libhdf5).
"""
import os

import h5py
import numpy as np

with h5py.File("swmr_past_eof.h5", "w", libver="latest") as f:
    d = f.create_dataset("d", shape=(0,), maxshape=(None,), chunks=(256,), dtype="i4")
    f.swmr_mode = True
    for i in range(4):
        d.resize(((i + 1) * 256,))
        d[i * 256:] = np.arange(i * 256, (i + 1) * 256, dtype="i4") + 1
        d.flush()
with h5py.File("swmr_past_eof.h5", "r") as f:
    last = f["d"].id.get_chunk_info(3)
assert last.byte_offset + last.size == os.path.getsize("swmr_past_eof.h5")
os.truncate("swmr_past_eof.h5", last.byte_offset + 512)
with h5py.File("swmr_past_eof.h5", "r", swmr=True) as f:
    got = f["d"][:]
want = np.concatenate([np.arange(1, 897, dtype="i4"), np.zeros(128, dtype="i4")])
assert (got == want).all()
print("generated swmr_past_eof.h5")

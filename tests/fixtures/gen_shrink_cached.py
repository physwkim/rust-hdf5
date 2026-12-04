#!/usr/bin/env python3
"""Generate the fixture of `tests/shrink_cached.rs`: libhdf5's file when a
shrink cuts the chunks its cache holds and never stored.

  shrink_cached.h5 (libver latest, default chunk cache):
    "d" : int32[16] in chunks of 4, unlimited, written 0..16 whole, then
          shrunk to 6. Chunks 2 and 3 leave the cache unstored; chunk 1,
          cut by the new extent, is filled past it and stays cached with
          chunk 0 until the close.
    "e" : int32[8] contiguous, all 7, made and written after the shrink, so
          its storage lies before every chunk of "d".

Regenerate with:  python3 gen_shrink_cached.py [OUT]  (from this dir)
Requires h5py (libhdf5).
"""
import sys

import h5py
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "shrink_cached.h5"

with h5py.File(OUT, "w", libver="latest") as f:
    d = f.create_dataset("d", (16,), "<i4", chunks=(4,), maxshape=(None,))
    d[0:16] = np.arange(16, dtype="<i4")
    d.resize((6,))
    e = f.create_dataset("e", (8,), "<i4")
    e[...] = 7

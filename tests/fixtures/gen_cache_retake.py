#!/usr/bin/env python3
"""Write libhdf5's file for `tests/cache_retake.rs`: libhdf5's placement when
a write meets a chunk its own earlier part evicted. libhdf5 stores each
chunk as the cache lets it go and reads it back from the file.

  OUT (libver latest, libhdf5 2.0's chunk cache: 8191 slots,
  8 MiB, which 1.14.6 is given too):
    "retake" : int32 (1024, 4096) in 64x64 chunks. Rows 64..1024 of
               columns 0..2048 are written (480 chunks), then row block 0
               of them (32 more, the cache full), then rows 0..128 of
               columns 0..2112: its chunk (0, 32) evicts (1, 0), which the
               same write reaches next.
    "fa", "ea", "bt2" : int32 (2048, 2048) in 64x64 chunks under each index
               (fixed, (None, 2048), (None, None) maximum shapes), written in
               six parts that overlap and evict one another.

The file holds 48 MiB, so it is not kept: the test runs this script into a
scratch path with each libhdf5.

Run with:  python3 gen_cache_retake.py OUT
Requires h5py (libhdf5).
"""
import sys

import h5py
import numpy as np

OUT = sys.argv[1]


def w(d, rows, cols, v):
    d[rows[0]:rows[1], cols[0]:cols[1]] = np.full((rows[1] - rows[0], cols[1] - cols[0]), v, "<i4")


with h5py.File(OUT, "w", libver="latest", rdcc_nslots=8191, rdcc_nbytes=8 << 20) as f:
    d = f.create_dataset("retake", (1024, 4096), "<i4", chunks=(64, 64))
    w(d, (64, 1024), (0, 2048), 1)
    w(d, (0, 64), (0, 2048), 2)
    w(d, (0, 128), (0, 2112), 3)
    for name, kw in [("fa", {}), ("ea", {"maxshape": (None, 2048)}), ("bt2", {"maxshape": (None, None)})]:
        d = f.create_dataset(name, (2048, 2048), "<i4", chunks=(64, 64), **kw)
        w(d, (0, 1), (0, 2048), 1)
        w(d, (0, 2048), (0, 1), 2)
        w(d, (64, 1088), (64, 1088), 3)
        w(d, (1000, 2048), (0, 2048), 4)
        w(d, (0, 2048), (1030, 1031), 5)
        w(d, (5, 6), (0, 2048), 6)

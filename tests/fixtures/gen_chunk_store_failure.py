#!/usr/bin/env python3
"""Generate the fixture of `tests/chunk_store_failure.rs`: libhdf5's file when
chunks the cache holds cannot be stored. A mandatory LZF filter fails every
chunk it cannot shrink, as H5Zlzf does, and noise is such a chunk.

  chunk_store_failure.h5 (default file creation and chunk cache):
    "good" : int32[16] in chunks of 8, values 0..16.
    "bad"  : int32[32] in chunks of 8 through mandatory LZF, written four
             elements a call, so no write covers a chunk whole: chunks 0
             and 2 noise, chunks 1 and 3 sevens. Every write succeeds, the
             chunks staying in the cache. Closing the file closes "bad":
             chunks 0 and 2 fail to store, and libhdf5 reports that, drops
             them, stores 1 and 3 and writes the file.

libhdf5 1.14.6 and 2.0 crash later, ending the library with the dataset whose
close failed still open; the file is whole by then.

Regenerate with:  python3 gen_chunk_store_failure.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py
import numpy as np

OUT = "chunk_store_failure.h5"


def dataset(fid, name, n, lzf):
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_chunk((8,))
    if lzf:
        dcpl.set_filter(h5py.h5z.FILTER_LZF, h5py.h5z.FLAG_MANDATORY)
    space = h5py.h5s.create_simple((n,))
    return h5py.h5d.create(fid, name.encode(), h5py.h5t.STD_I32LE, space, dcpl=dcpl)


fid = h5py.h5f.create(OUT.encode(), h5py.h5f.ACC_TRUNC)
good = dataset(fid, "good", 16, False)
good.write(h5py.h5s.ALL, h5py.h5s.ALL, np.arange(16, dtype="<i4"))
bad = dataset(fid, "bad", 32, True)
noise = np.random.default_rng(1).integers(-(2**31), 2**31, 32, dtype="<i4")
data = np.where(np.arange(32) // 8 % 2 == 0, noise, 7).astype("<i4")
for start in range(0, 32, 4):
    fspace = bad.get_space()
    fspace.select_hyperslab((start,), (4,))
    bad.write(h5py.h5s.create_simple((4,)), fspace, data[start:start + 4])
# A dataset close that failed crashes libhdf5 on any later close: the file's
# close closes both datasets.
fid._close()

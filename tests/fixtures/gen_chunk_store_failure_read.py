#!/usr/bin/env python3
"""Generate the fixture of `tests/chunk_store_failure.rs`'s read case:
libhdf5's file when a read meets a chunk it let go and whose store fails.

  chunk_store_failure_read.h5 (2.0's chunk cache, 8191 slots and 8 MiB):
    "d" : int32[21 * 131072] in 512 KiB chunks through mandatory LZF, which
          fails every chunk it cannot shrink, as H5Zlzf does. Chunks 0..16
          are stored as sevens and the file closed. Reopened, chunk 20 is
          written with noise; a read of all of "d" lets it go to make room
          for chunks 0..16 and then meets it: its store fails, the read
          fails, and the chunk is gone, so a read of it after reads fill,
          as does the file.

The script checks what libhdf5 1.14.6 and 2.0 both do: the read fails and
the read after it gives fill.

Regenerate with:  python3 gen_chunk_store_failure_read.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py
import numpy as np

OUT = "chunk_store_failure_read.h5"
C = 131072


def chunk_space(d, start, n):
    fspace = d.get_space()
    fspace.select_hyperslab((start,), (n,))
    return h5py.h5s.create_simple((n,)), fspace


fid = h5py.h5f.create(OUT.encode(), h5py.h5f.ACC_TRUNC)
dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
dcpl.set_chunk((C,))
dcpl.set_filter(h5py.h5z.FILTER_LZF, h5py.h5z.FLAG_MANDATORY)
space = h5py.h5s.create_simple((21 * C,))
d = h5py.h5d.create(fid, b"d", h5py.h5t.STD_I32LE, space, dcpl=dcpl)
for i in range(16):
    d.write(*chunk_space(d, i * C, C), np.full(C, 7, "<i4"))
del d
fid._close()

fid = h5py.h5f.open(OUT.encode(), h5py.h5f.ACC_RDWR)
dapl = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)
dapl.set_chunk_cache(8191, 8 * 1024 * 1024, 0.75)
d = h5py.h5d.open(fid, b"d", dapl=dapl)
noise = np.random.default_rng(5).integers(-(2**31), 2**31, C, dtype="<i4")
d.write(*chunk_space(d, 20 * C, C), noise)
try:
    d.read(*chunk_space(d, 0, 21 * C), np.zeros(21 * C, "<i4"))
    raise SystemExit("the read that meets chunk 20 succeeded")
except OSError:
    pass
again = np.ones(3, "<i4")
d.read(*chunk_space(d, 20 * C, 3), again)
assert again.tolist() == [0, 0, 0], again
del d
fid._close()

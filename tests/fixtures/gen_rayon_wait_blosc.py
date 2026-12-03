#!/usr/bin/env python3
"""Generate `rayon_wait_blosc.h5` for `tests/rayon_wait.rs`: dataset "d",
the int32 values 0..2**19 in one 2 MiB chunk that hdf5plugin's Blosc filter
(c-blosc 1.21) stores with LZ4 and byte shuffle in several blocks, enough
for the crate to decode them on its pool.

  ~/micromamba/envs/tomo/bin/python -I tests/fixtures/gen_rayon_wait_blosc.py tests/fixtures/rayon_wait_blosc.h5
"""
import sys

import h5py
import hdf5plugin
import numpy as np

data = np.arange(1 << 19, dtype="<i4")
with h5py.File(sys.argv[1], "w") as f:
    f.create_dataset(
        "d", data=data, chunks=data.shape,
        **hdf5plugin.Blosc(cname="lz4", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE),
    )
with h5py.File(sys.argv[1]) as f:
    raw = f["d"].id.read_direct_chunk((0,))[1]
    nbytes, blocksize = (int.from_bytes(raw[i:i + 4], "little") for i in (4, 8))
    assert nbytes == data.nbytes and nbytes // blocksize >= 2, (nbytes, blocksize)
    assert (f["d"][...] == data).all()

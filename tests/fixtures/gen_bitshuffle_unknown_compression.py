#!/usr/bin/env python3
"""Generate the fixture of `tests/bitshuffle_unknown_compression.rs`.

  bitshuffle_unknown_compression.h5: int32 0..40 in one chunk of 40, through
  bitshuffle with compression option c, as "c<c>" for each c of CODES.

bshuf_h5_set_local lets a compression value other than 0, LZ4 (2) and Zstd
(3) through, pushing an error it does not return, and bshuf_h5_filter
bit-shuffles without compressing for it (lib/bitshuffle/src/
bshuf_h5filter.c:76-89, :134, :178, hdf5plugin v6.0.0): the chunk is the
one value 0 gives.

Run with h5py on libhdf5 2.0 first, then on 1.14.6 (whose file is kept):
  HDF5PLUGIN_PLUGINS=<hdf5plugin>/plugins python3 gen_bitshuffle_unknown_compression.py
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import h5py
import numpy as np

import plugin_filters

plugin_filters.register()

NAME = "bitshuffle_unknown_compression.h5"
CODES = [0, 1, 4, 5, 255, 1 << 31]

with h5py.File(NAME, "w") as f:
    for c in CODES:
        f.create_dataset(f"c{c}", data=np.arange(40, dtype="<i4"), chunks=(40,),
                         compression=32008, compression_opts=(0, c))
with h5py.File(NAME, "r") as f:
    for c in CODES:
        d = f[f"c{c}"]
        print(h5py.version.hdf5_version, c, d.id.get_create_plist().get_filter(0)[2],
              d.id.read_direct_chunk((0,))[1][:8].hex())

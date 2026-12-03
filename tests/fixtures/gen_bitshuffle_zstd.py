#!/usr/bin/env python3
"""Generate the fixture of `tests/bitshuffle_zstd.rs`.

  bitshuffle_zstd.h5: through hdf5plugin's Bitshuffle(nelems, cname="zstd",
  clevel), each dataset of DATASETS: its dtype, shape, chunk, nelems and
  clevel, every value i * i % 1000 cast to the dtype.

Bitshuffle(cname="zstd") appends (nelems, 3, clevel) as an optional filter
(src/hdf5plugin/_filters.py:145-146, hdf5plugin v6.0.0), and
bshuf_h5_set_local puts the version and the element size before them
(lib/bitshuffle/src/bshuf_h5filter.c:44-64).

Run with h5py on libhdf5 2.0 first, then on 1.14.6 (whose file is kept):
  HDF5PLUGIN_PLUGINS=<hdf5plugin>/plugins python3 gen_bitshuffle_zstd.py
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import h5py
import numpy as np

import plugin_filters

plugin_filters.register()
try:
    from hdf5plugin import Bitshuffle
except ImportError:
    Bitshuffle = None

NAME = "bitshuffle_zstd.h5"
# name: dtype, shape, chunk, nelems, clevel
DATASETS = {
    "l1": ("<i4", (100,), (40,), 0, 1),
    "l3": ("<i4", (100,), (40,), 0, 3),
    "l22": ("<i4", (100,), (40,), 0, 22),
    "blocks16": ("<i4", (100,), (37,), 16, 3),
    "u1": ("u1", (12, 7), (5, 7), 0, 3),
    "i2": ("<i2", (12, 7), (5, 7), 0, 3),
    "f8": ("<f8", (12, 7), (5, 7), 0, 3),
    "big": ("<u2", (5000,), (3000,), 0, 3),
}


def values(dtype, shape):
    n = int(np.prod(shape))
    return (np.arange(n, dtype=np.int64) ** 2 % 1000).astype(dtype).reshape(shape)


def options(nelems, clevel):
    opts = (nelems, 3, clevel)
    if Bitshuffle is not None:
        assert Bitshuffle(nelems=nelems, cname="zstd", clevel=clevel).filter_options == opts
    return opts


with h5py.File(NAME, "w") as f:
    for name, (dtype, shape, chunk, nelems, clevel) in DATASETS.items():
        f.create_dataset(name, data=values(dtype, shape), chunks=chunk,
                         compression=32008, compression_opts=options(nelems, clevel))
with h5py.File(NAME, "r") as f:
    for name, (dtype, shape, _, _, _) in DATASETS.items():
        d = f[name]
        assert (d[()] == values(dtype, shape)).all(), name
        print(h5py.version.hdf5_version, name, d.id.get_create_plist().get_filter(0)[2],
              d.id.read_direct_chunk((0,) * len(shape))[1][:16].hex())

#!/usr/bin/env python3
"""Generate the fixture of `tests/blosc_constructor.rs`.

  blosc_constructor.h5: through hdf5plugin's Blosc(cname, clevel, shuffle),
    "<cname>_<clevel>_<shuffle>": int32 (100,) in chunks of (40,), for each
      cname of CNAMES, clevel of LEVELS and shuffle of SHUFFLES;
    "<dtype>": Blosc() over (12, 7) in chunks of (5, 7), for each of DTYPES.
  Every value is i % 17.

Blosc() appends (0, 0, 0, 0, clevel, shuffle, compressor) as an optional
filter (src/hdf5plugin/_filters.py:197-204, hdf5plugin v6.0.0; h5py
_hl/filters.py:299), and blosc_set_local fills the first four.

Run with h5py on libhdf5 2.0 first, then on 1.14.6 (whose file is kept):
  HDF5PLUGIN_PLUGINS=<hdf5plugin>/plugins python3 gen_blosc_constructor.py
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
    from hdf5plugin import Blosc
except ImportError:
    Blosc = None

NAME = "blosc_constructor.h5"
CNAMES = {"blosclz": 0, "lz4": 1, "lz4hc": 2, "snappy": 3, "zlib": 4, "zstd": 5}
LEVELS = [0, 5, 9]
SHUFFLES = [0, 1, 2]
DTYPES = ["u1", "<i2", "<f8"]


def options(cname, clevel, shuffle):
    opts = (0, 0, 0, 0, clevel, shuffle, CNAMES[cname])
    if Blosc is not None:
        assert Blosc(cname=cname, clevel=clevel, shuffle=shuffle).filter_options == opts
    return opts


with h5py.File(NAME, "w") as f:
    for cname in CNAMES:
        for clevel in LEVELS:
            for shuffle in SHUFFLES:
                f.create_dataset(f"{cname}_{clevel}_{shuffle}",
                                 data=np.arange(100, dtype="<i4") % 17, chunks=(40,),
                                 compression=32001,
                                 compression_opts=options(cname, clevel, shuffle))
    for dtype in DTYPES:
        f.create_dataset(dtype.lstrip("<"), data=(np.arange(84) % 17).astype(dtype).reshape(12, 7),
                         chunks=(5, 7), compression=32001,
                         compression_opts=options("lz4", 5, 1))
with h5py.File(NAME, "r") as f:
    print(h5py.version.hdf5_version, len(f), f["lz4_5_1"].id.get_create_plist().get_filter(0)[:3],
          f["f8"].id.get_create_plist().get_filter(0)[:3])

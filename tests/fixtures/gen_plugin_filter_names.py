#!/usr/bin/env python3
"""Generate the fixtures of `tests/plugin_filter_names.rs`.

  plugin_filter_names_<bound>.h5, for libver "earliest" (a version-1 filter
  pipeline message) and "v110" (version 2): float32 0..64 in chunks of 16
  through each filter of FILTERS, hdf5plugin's registered (plugin_filters.py).
  plugin_filter_names_renamed.h5: the "earliest" file with the name stored
    for bitshuffle capitalized (a version-1 object header carries no
    checksum).

H5O__pline_encode writes the name a filter was registered under when the
message carries none of its own (H5Opline.c:310-315 at eeba6ab8); in
version 2 only for a filter at or above H5Z_FILTER_RESERVED (:300). A
stored message is never encoded again, so a name it carries stays.

Run with h5py on libhdf5 2.0 first, then on 1.14.6 (whose files are kept):
  HDF5PLUGIN_PLUGINS=<hdf5plugin>/plugins python3 gen_plugin_filter_names.py
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import h5py
import numpy as np

import plugin_filters

plugin_filters.register()

# name -> (h5py compression, client data)
FILTERS = {
    "gzip": ("gzip", 6),
    "bzip2": (307, (9,)),
    "lzf": ("lzf", None),
    "blosc": (32001, (0, 0, 0, 0, 5, 1, 1)),
    "lz4": (32004, (0,)),
    "bshuf": (32008, (0, 2)),
    "zstd": (32015, (3,)),
}

for bound in ["earliest", "v110"]:
    with h5py.File(f"plugin_filter_names_{bound}.h5", "w", libver=bound) as f:
        for name, (compression, opts) in FILTERS.items():
            f.create_dataset(name, data=np.arange(64, dtype="<f4"), chunks=(16,),
                             compression=compression, compression_opts=opts)
    print(h5py.version.hdf5_version, bound, "written")

buf = bytearray(open("plugin_filter_names_earliest.h5", "rb").read())
stored = b"bitshuffle; see https://github.com/kiyo-masui/bitshuffle"
at = buf.find(stored)
assert at > 0 and buf.find(stored, at + 1) < 0
buf[at:at + 1] = b"B"
open("plugin_filter_names_renamed.h5", "wb").write(buf)

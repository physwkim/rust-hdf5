#!/usr/bin/env python3
"""Generate the fixture of `tests/missing_codec_feature.rs`: one dataset
for each codec a cargo feature of the crate builds, written through
hdf5plugin 6.0.0 (or h5py's gzip), whose chunks a build without that
feature can neither encode nor decode.

  missing_codec_feature.h5: i4[16], chunks of 8, values 3 * i + 1, one
  dataset per entry of DATASETS, each filter appended as h5py appends it
  (H5Z_FLAG_OPTIONAL).

With the argument "unavailable", and no plugin to be found, the script
checks instead what libhdf5 does at H5Dcreate with each of these pipelines,
and with ZFP (32013), which no cargo feature builds, when the filter is not
registered (H5Z__prelude_callback, H5Z.c:787-788 at eeba6ab8): an optional
filter is created and its chunks written unfiltered with its mask bit set,
and a mandatory one fails the create.

Without hdf5plugin installed, HDF5PLUGIN_PLUGINS must name the plugins
directory of an hdf5plugin install (plugin_filters.py).

Regenerate with:  python3 gen_missing_codec_feature.py  (from this dir);
check another libhdf5 against the file with the argument "check".
"""
import os
import sys

import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t, h5z

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NAME = "missing_codec_feature.h5"
DATA = np.arange(16, dtype="<i4") * 3 + 1


def datasets():
    import hdf5plugin as p

    return {
        "deflate": {"compression": "gzip"},
        "lz4": p.LZ4(),
        "zstd": p.Zstd(),
        "bzip2": p.BZip2(),
        "blosc": p.Blosc(cname="lz4"),
        "blosc_zlib": p.Blosc(cname="zlib"),
        "blosc_zstd": p.Blosc(cname="zstd"),
        "blosc2": p.Blosc2(cname="blosclz"),
        "blosc2_zlib": p.Blosc2(cname="zlib"),
        "blosc2_zstd": p.Blosc2(cname="zstd"),
        "bshuf_lz4": p.Bitshuffle(),
        "bshuf_zstd": p.Bitshuffle(cname="zstd"),
    }


def build():
    import plugin_filters

    plugin_filters.register()
    with h5py.File(NAME, "w", libver="latest") as f:
        for name, filters in datasets().items():
            f.create_dataset(name, data=DATA, chunks=(8,), **filters)


def check():
    import plugin_filters

    plugin_filters.register()
    with h5py.File(NAME, "r") as f:
        for name in f:
            assert (f[name][...] == DATA).all(), (h5py.version.hdf5_version, name)


def unavailable():
    with h5py.File(NAME, "r") as f:
        pipelines = {
            name: [f[name].id.get_create_plist().get_filter(i)[:3]
                   for i in range(f[name].id.get_create_plist().get_nfilters())]
            for name in f
        }
    pipelines["zfp"] = [(32013, h5z.FLAG_OPTIONAL, ())]
    for name, pipeline in pipelines.items():
        (fid, flags, cd), = pipeline
        assert flags & h5z.FLAG_OPTIONAL, name
        if h5z.filter_avail(fid):
            continue
        for flags in (h5z.FLAG_OPTIONAL, h5z.FLAG_MANDATORY):
            with h5py.File("unavailable.h5", "w") as f:
                dcpl = h5p.create(h5p.DATASET_CREATE)
                dcpl.set_chunk((8,))
                dcpl.set_filter(fid, flags, cd)
                try:
                    ds = h5d.create(f.id, b"d", h5t.STD_I32LE, h5s.create_simple((16,)), dcpl=dcpl)
                except ValueError as e:
                    assert flags == h5z.FLAG_MANDATORY, (name, e)
                    assert f"required filter {fid} is not registered" in str(e), (name, e)
                    continue
                assert flags == h5z.FLAG_OPTIONAL, name
                ds.write(h5s.ALL, h5s.ALL, DATA)
                f.flush()
                for i in range(2):
                    info = ds.get_chunk_info(i)
                    assert (info.filter_mask, info.size) == (1, 32), (name, info)
    os.remove("unavailable.h5")
    print(h5py.version.hdf5_version, "unavailable: checked", len(pipelines), "pipelines")


match sys.argv[1:2]:
    case ["check"]:
        check()
    case ["unavailable"]:
        unavailable()
    case _:
        build()
        check()

#!/usr/bin/env python3
"""Generate the fixture of `tests/plugin_set_local.rs`: the parameters the
bitshuffle, blosc and blosc2 filters of hdf5plugin 6.0.0 and h5py's LZF
filter fill in at H5Dcreate through their set_local callbacks, over several
datatypes and chunk shapes.

  plugin_set_local.h5 : one chunked dataset per case of CASES, each written
  with data() unless UNWRITTEN. Each filter is appended as h5py appends an
  hdf5plugin filter or compression='lzf' (H5Pset_filter, H5Z_FLAG_OPTIONAL,
  the options below), so the stored pipeline message is what set_local made
  of those options.

REFUSED lists the datasets whose set_local refuses the options, so
H5Dcreate fails; the script checks each is refused.

Without hdf5plugin installed, HDF5PLUGIN_PLUGINS must name the plugins
directory of an hdf5plugin install (plugin_filters.py).

Regenerate with:  python3 gen_plugin_set_local.py  (from this dir)
"""
import os
import sys

import h5py
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plugin_filters  # noqa: E402

plugin_filters.register()
try:
    import hdf5plugin
except ImportError:
    hdf5plugin = None

NAME = "plugin_set_local.h5"
T = h5py.h5t
LZF, BLOSC, BSHUF, BLOSC2 = 32000, 32001, 32008, 32026

# The options hdf5plugin's filter classes pass (hdf5plugin/_filters.py).
BSHUF_NONE = (0, 0)  # Bitshuffle(cname="none")
BSHUF_LZ4 = (0, 2)  # Bitshuffle(), cname="lz4"
BSHUF_LZ4_16 = (16, 2)  # Bitshuffle(nelems=16)
BSHUF_ZSTD = (0, 3, 3)  # Bitshuffle(cname="zstd")
BLOSC_LZ4 = (0, 0, 0, 0, 5, 1, 1)  # Blosc()
BLOSC_BLOSCLZ_9 = (0, 0, 0, 0, 9, 0, 0)  # Blosc("blosclz", 9, Blosc.NOSHUFFLE)
BLOSC_BITSHUFFLE = (0, 0, 0, 0, 5, 2, 1)  # Blosc(shuffle=Blosc.BITSHUFFLE)
BLOSC2_BLOSCLZ = (0, 0, 0, 0, 5, 1, 0)  # Blosc2()
BLOSC2_LZ4_7 = (0, 0, 0, 0, 7, 2, 1)  # Blosc2("lz4", 7, Blosc2.BITSHUFFLE)

if hdf5plugin is not None:
    assert hdf5plugin.Bitshuffle(cname="none").filter_options == BSHUF_NONE
    assert hdf5plugin.Bitshuffle().filter_options == BSHUF_LZ4
    assert hdf5plugin.Bitshuffle(nelems=16).filter_options == BSHUF_LZ4_16
    assert hdf5plugin.Bitshuffle(cname="zstd").filter_options == BSHUF_ZSTD
    assert hdf5plugin.Blosc().filter_options == BLOSC_LZ4
    assert hdf5plugin.Blosc("blosclz", 9, hdf5plugin.Blosc.NOSHUFFLE).filter_options == BLOSC_BLOSCLZ_9
    assert hdf5plugin.Blosc(shuffle=hdf5plugin.Blosc.BITSHUFFLE).filter_options == BLOSC_BITSHUFFLE
    assert hdf5plugin.Blosc2().filter_options == BLOSC2_BLOSCLZ
    assert hdf5plugin.Blosc2("lz4", 7, hdf5plugin.Blosc2.BITSHUFFLE).filter_options == BLOSC2_LZ4_7
for fid in (LZF, BLOSC, BSHUF, BLOSC2):
    assert h5py.h5z.filter_avail(fid), f"filter {fid} is not available"


def compound(size, members):
    t = T.create(T.COMPOUND, size)
    for name, offset, mtype in members:
        t.insert(name.encode(), offset, mtype)
    return t


def fixed_string(n):
    t = T.C_S1.copy()
    t.set_size(n)
    return t


CMPD = compound(10, [("a", 0, T.STD_I16LE), ("b", 2, T.IEEE_F64LE)])

# name, file type, chunk, filters as (id, options)
CASES = [
    ("bs_u1", T.STD_U8LE, (8,), [(BSHUF, BSHUF_NONE)]),
    ("bs_i4_lz4", T.STD_I32LE, (16,), [(BSHUF, BSHUF_LZ4)]),
    ("bs_f8be_lz4_2d", T.IEEE_F64BE, (4, 4), [(BSHUF, BSHUF_LZ4)]),
    ("bs_arr_lz4", T.array_create(T.STD_U16LE, (3,)), (8,), [(BSHUF, BSHUF_LZ4)]),
    ("bs_cmpd", CMPD, (8,), [(BSHUF, BSHUF_NONE)]),
    ("bs_block16", T.STD_I32LE, (32,), [(BSHUF, BSHUF_LZ4_16)]),
    ("bs_zstd", T.STD_I16LE, (8,), [(BSHUF, BSHUF_ZSTD)]),
    ("bs_bare", T.STD_I32LE, (8,), [(BSHUF, ())]),
    ("bs_twice", T.STD_I16LE, (8,), [(BSHUF, BSHUF_NONE), (BSHUF, BSHUF_NONE)]),
    ("bl_i4", T.STD_I32LE, (8,), [(BLOSC, BLOSC_LZ4)]),
    ("bl_f8_2d", T.IEEE_F64LE, (4, 3), [(BLOSC, BLOSC_BLOSCLZ_9)]),
    ("bl_arr", T.array_create(T.STD_U16LE, (3,)), (4,), [(BLOSC, BLOSC_LZ4)]),
    ("bl_wide", fixed_string(300), (4,), [(BLOSC, BLOSC_BITSHUFFLE)]),
    ("bl_bare", T.STD_I16LE, (8,), [(BLOSC, ())]),
    ("b2_i4", T.STD_I32LE, (8,), [(BLOSC2, BLOSC2_BLOSCLZ)]),
    ("b2_f4_2d", T.IEEE_F32LE, (4, 3), [(BLOSC2, BLOSC2_BLOSCLZ)]),
    ("b2_arr_3d", T.array_create(T.STD_I16LE, (2,)), (2, 3, 4), [(BLOSC2, BLOSC2_LZ4_7)]),
    ("b2_bare_2d", T.STD_U8LE, (4, 4), [(BLOSC2, ())]),
    ("lzf_i4", T.STD_I32LE, (8,), [(LZF, ())]),
    ("lzf_f8be_2d", T.IEEE_F64BE, (4, 4), [(LZF, ())]),
    ("lzf_cmpd", CMPD, (4,), [(LZF, ())]),
    ("lzf_kept", T.STD_U16LE, (8,), [(LZF, (7, 9))]),
    ("bs_fill", T.STD_I32LE, (8,), [(BSHUF, BSHUF_LZ4)]),
]

# Fill values: bitshuffle's set_local leaves them alone, but the crate sets
# a fill after create, which must not localize the pipeline a second time.
FILLS = {"bs_fill": -1}

REFUSED = [
    # bshuf_h5_set_local refuses a block size that is not a multiple of 8.
    ("bs_block12", T.STD_I32LE, (16,), [(BSHUF, (12, 0))]),
]

# Created but not written: the crate encodes neither blosc2, bitshuffle with
# zstd, nor a bitshuffle whose second instance lacks its parameters.
UNWRITTEN = ("bs_zstd", "bs_twice", "b2_i4", "b2_f4_2d", "b2_arr_3d", "b2_bare_2d")


def dcpl(chunk, filters, fill, dtype):
    p = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    p.set_chunk(chunk)
    for fid, opts in filters:
        p.set_filter(fid, h5py.h5z.FLAG_OPTIONAL, opts)
    if fill is not None:
        p.set_fill_value(np.array(fill, dtype=dtype.dtype))
    return p


def shape(chunk):
    return (chunk[0] * 2,) + tuple(chunk[1:])


def data(dtype, chunk):
    n = int(np.prod(shape(chunk)))
    np_type = dtype.dtype
    if np_type.kind in "iu":
        v = (np.arange(n) * 37 % 251).astype(np_type)
    elif np_type.kind == "f":
        v = (np.arange(n) * 0.25 - 3).astype(np_type)
    elif np_type.kind == "S":
        v = np.array([b"s%d" % i * (i % 5 + 1) for i in range(n)], dtype=np_type)
    else:
        v = np.zeros(n, dtype=np_type)
        for i in range(n):
            if np_type.names:
                v[i] = (i % 300, i * 0.5)
            else:
                v[i] = np.arange(np_type.shape[0]) + i
    return v.reshape(shape(chunk) + np_type.shape)


with h5py.File(NAME, "w") as f:
    for name, dtype, chunk, filters in CASES:
        fill = FILLS.get(name)
        space = h5py.h5s.create_simple(shape(chunk))
        h5py.h5d.create(f.id, name.encode(), dtype, space, dcpl=dcpl(chunk, filters, fill, dtype))
        if name not in UNWRITTEN:
            f[name][...] = data(dtype, chunk)
    for name, dtype, chunk, filters in REFUSED:
        space = h5py.h5s.create_simple(shape(chunk))
        try:
            h5py.h5d.create(f.id, name.encode(), dtype, space, dcpl=dcpl(chunk, filters, None, dtype))
        except Exception:
            pass
        else:
            raise SystemExit(f"{name}: set_local took it")
        assert name not in f

with h5py.File(NAME, "r") as f:
    for name, *_ in CASES:
        plist = f[name].id.get_create_plist()
        print(name, [plist.get_filter(i)[2][:16] for i in range(plist.get_nfilters())])

#!/usr/bin/env python3
"""Generate the fixture of `tests/vds_fill_undefined.rs`: virtual datasets
whose fill value is undefined, read by libhdf5, which leaves an element no
mapping places as the buffer held it (H5Dvirtual.c:3438-3439 at eeba6ab8):
the caller's bytes, or zeros in a zeroed buffer.

  vds_fill_undefined.h5 (made by libhdf5):
    src           i32[4]: 1 2 3 4
    p_0, p_1      i32[2]: 10 11, 20 21
    whole         virtual i32[6], fill undefined: src onto [1, 5)
    absent        virtual i32[6], fill undefined: p_0 onto [0, 2) and
                  x of vds_fill_undefined_absent.h5, a file that does not
                  exist, onto [2, 6)
    printf        virtual i32[5], fill undefined: p_%b, blocks of 2 every 3
                  elements, unlimited, so element 2 is unmapped
    inner         virtual i32[6], fill undefined: src onto [0, 4)
    nested        virtual i32[6], fill 99: all of inner
    defined       virtual i32[6], fill 99: src onto [1, 5)
    caller_<V>    u8: the image of <V> as libhdf5 reads all of it into a
                  buffer of 0x77 bytes
    slice_<V>     u8: the same of the hyperslab SLICES[<V>]
    zeroed_<V>, zslice_<V>  u8: the same two reads into a zeroed buffer

Every H5Dread is called through ctypes, so that every result is libhdf5's.

Regenerate:  python3 gen_vds_fill_undefined.py  (from this dir); check
another libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import ctypes
import re
import sys

import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t

NAME = "vds_fill_undefined.h5"
I32 = h5t.STD_I32LE


def libhdf5():
    """The libhdf5 h5py runs on."""
    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps
                    if re.search(r"/libhdf5(-[0-9a-f]+)?\.so", line))
    lib = ctypes.CDLL(path)
    lib.H5Dread.argtypes = [ctypes.c_int64] * 5 + [ctypes.c_void_p]
    lib.H5Dread.restype = ctypes.c_int
    lib.H5Pset_fill_value.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.H5Pset_fill_value.restype = ctypes.c_int
    return lib


H5 = libhdf5()
SLICES = {"whole": ((0,), (3,)), "absent": ((1,), (4,)), "printf": ((1,), (4,)),
          "nested": ((3,), (3,)), "defined": ((4,), (2,))}


def read(ds, starts=None, counts=None, byte=0x77):
    """`ds`, or its hyperslab, as libhdf5 reads it into a buffer of `byte`."""
    if starts is None:
        n = int(np.prod(ds.shape))
        mspace = fspace = 0
    else:
        n = int(np.prod(counts))
        fs = ds.get_space()
        fs.select_hyperslab(starts, counts)
        ms = h5s.create_simple(counts)
        mspace, fspace = ms.id, fs.id
    out = np.full(n * 4, byte, np.uint8)
    assert H5.H5Dread(ds.id, I32.id, mspace, fspace, 0, out.ctypes.data) >= 0
    return out


def reads(ds, v):
    """The four reads of `v`, by dataset name prefix."""
    return (("caller_", read(ds)), ("slice_", read(ds, *SLICES[v])),
            ("zeroed_", read(ds, byte=0)), ("zslice_", read(ds, *SLICES[v], byte=0)))


def open_virtual(f, name):
    dapl = h5p.create(h5p.DATASET_ACCESS)
    dapl.set_virtual_view(h5d.VDS_LAST_AVAILABLE)
    return h5d.open(f.id, name.encode(), dapl=dapl)


def dcpl_with(fill):
    dcpl = h5p.create(h5p.DATASET_CREATE)
    if fill is None:
        assert H5.H5Pset_fill_value(dcpl.id, I32.id, None) >= 0
    else:
        dcpl.set_fill_value(np.array(fill, "<i4"))
    return dcpl


def virtual(f, name, maps, fill):
    dcpl = dcpl_with(fill)
    for vstart, vcount, file, src, sshape in maps:
        vspace = h5s.create_simple((6,))
        vspace.select_hyperslab(vstart, vcount)
        dcpl.set_virtual(vspace, file.encode(), src.encode(), h5s.create_simple(sshape))
    h5d.create(f.id, name.encode(), I32, h5s.create_simple((6,)), dcpl=dcpl)


def stored(f, name, values):
    f.create_dataset(name, data=np.array(values, "<i4"))


def build():
    with h5py.File(NAME, "w", libver="latest") as f:
        stored(f, "src", [1, 2, 3, 4])
        stored(f, "p_0", [10, 11])
        stored(f, "p_1", [20, 21])
        virtual(f, "whole", [((1,), (4,), ".", "src", (4,))], None)
        virtual(f, "absent", [((0,), (2,), ".", "p_0", (2,)),
                              ((2,), (4,), "vds_fill_undefined_absent.h5", "x", (4,))], None)
        dcpl = dcpl_with(None)
        vspace = h5s.create_simple((6,), (h5s.UNLIMITED,))
        vspace.select_hyperslab((0,), (h5s.UNLIMITED,), (3,), (2,))
        dcpl.set_virtual(vspace, b".", b"p_%b", h5s.create_simple((2,)))
        h5d.create(f.id, b"printf", I32, h5s.create_simple((6,), (h5s.UNLIMITED,)), dcpl=dcpl)
        virtual(f, "inner", [((0,), (4,), ".", "src", (4,))], None)
        virtual(f, "nested", [((0,), (6,), ".", "inner", (6,))], 99)
        virtual(f, "defined", [((1,), (4,), ".", "src", (4,))], 99)
        f.flush()
        for v in SLICES:
            ds = open_virtual(f, v)
            assert ds.shape == ((5,) if v == "printf" else (6,)), (v, ds.shape)
            for name, got in reads(ds, v):
                f.create_dataset(name + v, data=got)


def check():
    with h5py.File(NAME, "r") as f:
        for v in SLICES:
            for name, got in reads(open_virtual(f, v), v):
                want = f[name + v][...]
                assert (got == want).all(), (h5py.version.hdf5_version, name + v, got, want)


if sys.argv[1:2] != ["check"]:
    build()
check()

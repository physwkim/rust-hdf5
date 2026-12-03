#!/usr/bin/env python3
"""Generate the fixture of `tests/vds_background.rs`: a virtual dataset
whose compound sources lack members of the virtual compound, read by
libhdf5 into a buffer the caller filled, whose bytes a member no source
holds keeps, as H5Dread gathers its conversion background from the
caller's buffer (H5Dscatgath.c at eeba6ab8), while an unmapped element
reads as the fill value converted over a zeroed background (H5Dfill.c).

  vds_background.h5 (made by libhdf5):
    src_xy        xy[4], its padding 0xaa
    src_xy2       xy[4, 4]
    whole         virtual xyz[4]: all of src_xy
    part          virtual xyz[6], fill FILL: src_xy onto [1, 5)
    block         virtual xyz[4, 4], fill FILL: src_xy2[1:3, 0:3] onto
                  [0:2, 1:4] and src_xy2[3:4, 0:4] onto [3:4, 0:4]
    inner         virtual xy[6], fill xy (x 77, y 0.5): src_xy onto [1, 5)
    nested        virtual xyz[6]: all of inner
    caller_<V>    u8: the image of <V> as libhdf5 reads all of it into a
                  buffer of 0x77 bytes
    slice_<V>     u8: the same of the hyperslab SLICES[<V>]
    zeroed_<V>, zslice_<V>  u8: the same two reads into a zeroed buffer

h5py's own conversion functions are unregistered first, and every H5Dread
is called through ctypes, past h5py's compound proxy, so that every result
is libhdf5's.

Regenerate:  python3 gen_vds_background.py  (from this dir); check another
libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import ctypes
import re
import sys

import h5py
import numpy as np
from h5py import _conv, h5d, h5p, h5s, h5t

_conv.unregister_converters()
NAME = "vds_background.h5"


def libhdf5():
    """The libhdf5 h5py runs on."""
    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps
                    if re.search(r"/libhdf5(-[0-9a-f]+)?\.so", line))
    lib = ctypes.CDLL(path)
    for fn in (lib.H5Dread, lib.H5Dwrite):
        fn.argtypes = [ctypes.c_int64] * 5 + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
    return lib


H5 = libhdf5()


def compound(size, members):
    t = h5t.create(h5t.COMPOUND, size)
    for name, offset, mtype in members:
        t.insert(name.encode(), offset, mtype)
    return t


XY_MEMBERS = [("x", 0, h5t.STD_I32LE), ("y", 8, h5t.IEEE_F64LE)]
XY = compound(16, XY_MEMBERS)
XYZ = compound(24, XY_MEMBERS + [("z", 16, h5t.STD_I16LE)])
SHAPES = {"whole": (4,), "part": (6,), "block": (4, 4), "inner": (6,), "nested": (6,)}
TYPES = {"whole": XYZ, "part": XYZ, "block": XYZ, "inner": XY, "nested": XYZ}
SLICES = {"whole": ((1,), (2,)), "part": ((0,), (3,)), "block": ((0, 0), (4, 3)),
          "nested": ((3,), (3,))}


def xy(i):
    return (np.int32(-7 + 3 * i).tobytes() + b"\xaa" * 4
            + np.float64(1.5 * i - 2.25).tobytes())


def reads(ds, v):
    """The four reads of `v`, by dataset name prefix."""
    return (("caller_", read(ds, TYPES[v])), ("slice_", read(ds, TYPES[v], *SLICES[v])),
            ("zeroed_", read(ds, TYPES[v], byte=0)),
            ("zslice_", read(ds, TYPES[v], *SLICES[v], byte=0)))


def xyz_fill():
    return np.frombuffer(np.int32(1000).tobytes() + b"\x5a" * 4 + np.float64(-8.0).tobytes()
                         + np.int16(-300).tobytes() + b"\x5b" * 6, XYZ.dtype)


def xy_fill():
    return np.frombuffer(np.int32(77).tobytes() + b"\x00" * 4 + np.float64(0.5).tobytes(),
                         XY.dtype)


def write(ds, mtype, buf):
    if H5.H5Dwrite(ds.id, mtype.id, 0, 0, 0, buf.ctypes.data) < 0:
        raise RuntimeError("H5Dwrite failed")


def read(ds, mtype, starts=None, counts=None, byte=0x77):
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
    out = np.full(n * mtype.get_size(), byte, np.uint8)
    assert H5.H5Dread(ds.id, mtype.id, mspace, fspace, 0, out.ctypes.data) >= 0
    return out


def virtual(f, name, maps, fill=None):
    dcpl = h5p.create(h5p.DATASET_CREATE)
    if fill is not None:
        dcpl.set_fill_value(fill)
    for vstart, vcount, src, sstart, scount in maps:
        vspace = h5s.create_simple(SHAPES[name])
        vspace.select_hyperslab(vstart, vcount)
        sshape = SRC_SHAPES[src]
        sspace = h5s.create_simple(sshape)
        sspace.select_hyperslab(sstart, scount)
        dcpl.set_virtual(vspace, b".", src.encode(), sspace)
    h5d.create(f.id, name.encode(), TYPES[name], h5s.create_simple(SHAPES[name]), dcpl=dcpl)


SRC_SHAPES = {"src_xy": (4,), "src_xy2": (4, 4), "inner": (6,)}


def build():
    with h5py.File(NAME, "w", libver="latest") as f:
        ds = h5d.create(f.id, b"src_xy", XY, h5s.create_simple((4,)))
        write(ds, XY, np.frombuffer(b"".join(xy(i) for i in range(4)), np.uint8).copy())
        ds = h5d.create(f.id, b"src_xy2", XY, h5s.create_simple((4, 4)))
        write(ds, XY, np.frombuffer(b"".join(xy(i) for i in range(16)), np.uint8).copy())
        virtual(f, "whole", [((0,), (4,), "src_xy", (0,), (4,))])
        virtual(f, "part", [((1,), (4,), "src_xy", (0,), (4,))], xyz_fill())
        virtual(f, "block", [((0, 1), (2, 3), "src_xy2", (1, 0), (2, 3)),
                             ((3, 0), (1, 4), "src_xy2", (3, 0), (1, 4))], xyz_fill())
        virtual(f, "inner", [((1,), (4,), "src_xy", (0,), (4,))], xy_fill())
        virtual(f, "nested", [((0,), (6,), "inner", (0,), (6,))])
        f.flush()
        for v in SLICES:
            for name, got in reads(h5d.open(f.id, v.encode()), v):
                f.create_dataset(name + v, data=got)


def check():
    with h5py.File(NAME, "r") as f:
        for v in SLICES:
            for name, got in reads(h5d.open(f.id, v.encode()), v):
                want = f[name + v][...]
                assert (got == want).all(), (h5py.version.hdf5_version, name + v, got, want)


if sys.argv[1:2] != ["check"]:
    build()
check()

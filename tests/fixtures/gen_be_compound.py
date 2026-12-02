#!/usr/bin/env python3
"""Generate the fixture of `tests/be_compound.rs`: compounds whose members
are big-endian, read by libhdf5 into the compound of the same layout whose
members are little-endian, member by member as H5T__conv_struct_opt converts
them over the background H5Dread gathers from the caller's buffer
(H5Tconv_compound.c, H5Dscatgath.c at eeba6ab8), and a fill value given in
that little-endian compound, which H5O_fill_convert converts into the
big-endian one over a zeroed background (H5Ofill.c).

  be_compound.h5 (made by libhdf5):
    be            BE[4]: a i32be @0, b f64be @8, c enum u16be @16,
                  d i16be[2] @18, e u8 @22; its padding 0xaa
    nested        NESTED[4]: inner {x u16be @0, y i8 @2} @0, z f32be @4,
                  w b16be @8; its padding 0xaa
    caller_<D>    u8: the image of <D> as libhdf5 reads all of it, in the
                  little-endian twin of its datatype, into a buffer of 0x77
    fresh_<D>     u8: the same into a zeroed buffer
    slice_<D>     u8: the same of elements [1, 3) into a buffer of 0x77
    fill_host     u8: a fill value in BE's twin, its padding 0x77
    filled        BE[3], never written, whose fill value is fill_host
    fill_be       u8: filled as libhdf5 reads it in its own datatype

h5py's own conversion functions are unregistered first, and every H5Dread
is called through ctypes, past h5py's compound proxy, so that every result
is libhdf5's.

Regenerate:  python3 gen_be_compound.py  (from this dir); check another
libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import ctypes
import re
import struct
import sys

import h5py
import numpy as np
from h5py import _conv, h5d, h5p, h5s, h5t

_conv.unregister_converters()
NAME = "be_compound.h5"


def libhdf5():
    """The libhdf5 h5py runs on."""
    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps
                    if re.search(r"/libhdf5(-[0-9a-f]+)?\.so", line))
    lib = ctypes.CDLL(path)
    for fn in (lib.H5Dread, lib.H5Dwrite):
        fn.argtypes = [ctypes.c_int64] * 5 + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
    lib.H5Pset_fill_value.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.H5Pset_fill_value.restype = ctypes.c_int
    return lib


H5 = libhdf5()


def compound(size, members):
    t = h5t.create(h5t.COMPOUND, size)
    for name, offset, mtype in members:
        t.insert(name.encode(), offset, mtype)
    return t


def enum(base):
    t = h5t.enum_create(base)
    for name, value in (("X", 1), ("Y", 258), ("Z", 4097)):
        t.enum_insert(name.encode(), value)
    return t


def be_type(o):
    """BE in byte order `o`, "BE" or "LE"."""
    t = lambda name: getattr(h5t, name + o)
    return compound(24, [("a", 0, t("STD_I32")), ("b", 8, t("IEEE_F64")),
                         ("c", 16, enum(t("STD_U16"))),
                         ("d", 18, h5t.array_create(t("STD_I16"), (2,))),
                         ("e", 22, h5t.STD_U8LE)])


def nested_type(o):
    t = lambda name: getattr(h5t, name + o)
    inner = compound(4, [("x", 0, t("STD_U16")), ("y", 2, h5t.STD_I8LE)])
    return compound(12, [("inner", 0, inner), ("z", 4, t("IEEE_F32")),
                         ("w", 8, t("STD_B16"))])


TYPES = {"be": be_type, "nested": nested_type}
COUNT = 4


def be_element(i, o=">", pad=b"\xaa"):
    return (struct.pack(o + "i", -7 + 3 * i) + pad * 4 + struct.pack(o + "d", 1.5 * i - 2.25)
            + struct.pack(o + "H", (1, 258, 4097)[i % 3])
            + struct.pack(o + "hh", i, -i - 100) + bytes([i + 10]) + pad)


def nested_element(i):
    return (struct.pack(">H", 0x1234 + i) + struct.pack(">b", -i - 1) + b"\xaa"
            + struct.pack(">f", 0.75 - i) + struct.pack(">H", 0xa50f ^ i) + b"\xaa" * 2)


ELEMENTS = {"be": be_element, "nested": nested_element}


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


def reads(ds, name):
    twin = TYPES[name]("LE")
    return (("caller_", read(ds, twin)), ("fresh_", read(ds, twin, byte=0)),
            ("slice_", read(ds, twin, (1,), (2,))))


def fill_host():
    return np.frombuffer(be_element(5, "<", b"\x77"), np.uint8).copy()


def build():
    with h5py.File(NAME, "w", libver="latest") as f:
        for name, mk in TYPES.items():
            be = mk("BE")
            ds = h5d.create(f.id, name.encode(), be, h5s.create_simple((COUNT,)))
            image = np.frombuffer(b"".join(ELEMENTS[name](i) for i in range(COUNT)), np.uint8)
            assert H5.H5Dwrite(ds.id, be.id, 0, 0, 0, image.copy().ctypes.data) >= 0
        host = fill_host()
        f.create_dataset("fill_host", data=host)
        dcpl = h5p.create(h5p.DATASET_CREATE)
        twin = be_type("LE")
        assert H5.H5Pset_fill_value(dcpl.id, twin.id, host.ctypes.data) >= 0
        h5d.create(f.id, b"filled", be_type("BE"), h5s.create_simple((3,)), dcpl=dcpl)
        f.flush()
        for name in TYPES:
            for prefix, got in reads(h5d.open(f.id, name.encode()), name):
                f.create_dataset(prefix + name, data=got)
        f.create_dataset("fill_be", data=read(h5d.open(f.id, b"filled"), be_type("BE"),
                                              byte=0))


def check():
    with h5py.File(NAME, "r") as f:
        for name in TYPES:
            for prefix, got in reads(h5d.open(f.id, name.encode()), name):
                want = f[prefix + name][...]
                assert (got == want).all(), (h5py.version.hdf5_version, prefix + name, got, want)
        got = read(h5d.open(f.id, b"filled"), be_type("BE"), byte=0)
        assert (got == f["fill_be"][...]).all(), (h5py.version.hdf5_version, got)


if sys.argv[1:2] != ["check"]:
    build()
check()

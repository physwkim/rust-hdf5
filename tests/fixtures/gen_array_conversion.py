#!/usr/bin/env python3
"""Generate the fixture of `tests/array_conversion.rs`: array values converted
to an array of the same dimensions by libhdf5's H5T__conv_array, element by
element on the path of their bases, through a virtual dataset and through
H5Dwrite over stored data (H5Tconv_array.c, H5Dscatgath.c:752-756 at
eeba6ab8).

  array_conversion.h5 (made by libhdf5):
    vals_<S>        u8: the images of N elements of S, any padding 0xaa
    bg_<D>          u8: the images of N elements of D, every byte nonzero
    src_<S>         type S holding vals_<S>
    <S>_as_<D>      virtual, type D, mapping all of src_<S>
    ref_<S>_as_<D>  type D: what libhdf5 reads from <S>_as_<D> into a zeroed D
    w_<S>_as_<D>    type D: bg_<D>, then vals_<S> written over all of it
    s_<S>_as_<D>    type D: bg_<D>, then vals_<S>[2:] written over [2:]

f64_2x3_as_f64_6 and f64_2x3_as_f64_3x2 pair arrays of other dimensions,
which libhdf5 refuses; they have no reference.

h5py's own conversion functions are unregistered first, and every H5Dread
and H5Dwrite that converts is called through ctypes, past h5py's compound
proxy, so that every result is libhdf5's.

Regenerate:  python3 gen_array_conversion.py  (from this dir); check another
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
NAME = "array_conversion.h5"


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
N = 4


def compound(size, members):
    t = h5t.create(h5t.COMPOUND, size)
    for name, offset, mtype in members:
        t.insert(name.encode(), offset, mtype)
    return t


def enum(base, members):
    t = h5t.enum_create(base)
    for name, value in members:
        t.enum_insert(name.encode(), value)
    return t


def array(base, dims):
    return h5t.array_create(base, dims)


XY = compound(16, [("x", 0, h5t.STD_I32LE), ("y", 8, h5t.IEEE_F64LE)])
XYZ = compound(24, [("x", 0, h5t.STD_I32LE), ("y", 8, h5t.IEEE_F64LE),
                    ("z", 16, h5t.STD_I16LE)])
ABC = enum(h5t.STD_I16LE, [("a", 1), ("b", 2), ("c", 3)])
XYZ_ENUM = enum(h5t.STD_U8LE, [("x", 7), ("y", 8), ("z", 9)])
TYPES = {
    "i32_3": array(h5t.STD_I32LE, (3,)),
    "i16be_3": array(h5t.STD_I16BE, (3,)),
    "f64_2x3": array(h5t.IEEE_F64LE, (2, 3)),
    "f32_2x3": array(h5t.IEEE_F32LE, (2, 3)),
    "f64_6": array(h5t.IEEE_F64LE, (6,)),
    "f64_3x2": array(h5t.IEEE_F64LE, (3, 2)),
    "abc_2": array(ABC, (2,)),
    "xyz_2": array(XYZ_ENUM, (2,)),
    "xy_2": array(XY, (2,)),
    "xyz_c2": array(XYZ, (2,)),
    "c_arr": compound(16, [("v", 0, array(h5t.STD_I32LE, (3,))), ("w", 12, h5t.STD_U8LE)]),
    "c_arr2": compound(8, [("w", 0, h5t.STD_U16LE), ("v", 2, array(h5t.STD_I16BE, (3,)))]),
}
PAIRS = [("i32_3", "i16be_3"), ("f64_2x3", "f32_2x3"), ("abc_2", "xyz_2"),
         ("xy_2", "xyz_c2"), ("c_arr", "c_arr2")]
REFUSED = [("f64_2x3", "f64_6"), ("f64_2x3", "f64_3x2")]
I32 = [-40000, 40000, 7, -7, 32767, 32768, -32768, -32769, 0, 1, -1, 123456]


def xy(i):
    return (np.int32(-7 + 3 * i).tobytes() + b"\xaa" * 4
            + np.float64(1.5 * i - 2.25).tobytes())


def vals(s):
    if s == "i32_3":
        out = np.array(I32, "<i4").tobytes()
    elif s == "f64_2x3":
        out = np.array([1.1 * k - 13.3 for k in range(6 * N)], "<f8").tobytes()
    elif s == "abc_2":
        out = np.array([1, 2, 3, 0, 4, 5, -1, 2], "<i2").tobytes()
    elif s == "xy_2":
        out = b"".join(xy(i) for i in range(2 * N))
    elif s == "c_arr":
        out = b"".join(np.array(I32[3 * i:3 * i + 3], "<i4").tobytes()
                       + np.uint8(250 + i).tobytes() + b"\xaa" * 3 for i in range(N))
    return np.frombuffer(out, np.uint8)


def bg(d):
    size = TYPES[d].get_size()
    return np.array([0x40 + (k % 0x3f) for k in range(N * size)], np.uint8)


def read(ds, mtype, n):
    out = np.zeros(n * mtype.get_size(), np.uint8)
    assert H5.H5Dread(ds.id, mtype.id, 0, 0, 0, out.ctypes.data) >= 0
    return out


def write(ds, mtype, buf, mspace=None, fspace=None):
    m, f = (0, 0) if mspace is None else (mspace.id, fspace.id)
    if H5.H5Dwrite(ds.id, mtype.id, m, f, 0, buf.ctypes.data) < 0:
        raise RuntimeError("H5Dwrite failed")


def written(f, name, s, d, part):
    t = TYPES[d]
    ds = h5d.create(f.id, name.encode(), t, h5s.create_simple((N,)))
    write(ds, t, bg(d))
    v = vals(s)
    if part:
        size = TYPES[s].get_size()
        fspace = ds.get_space()
        fspace.select_hyperslab((2,), (N - 2,))
        write(ds, TYPES[s], v[2 * size:].copy(), h5s.create_simple((N - 2,)), fspace)
    else:
        write(ds, TYPES[s], v)
    return read(ds, t, N)


def scratch():
    return h5py.File("scratch", "w", driver="core", backing_store=False, libver="latest")


def build():
    with h5py.File(NAME, "w", libver="latest") as f:
        for s in {s for s, _ in PAIRS + REFUSED}:
            f.create_dataset("vals_" + s, data=vals(s))
            ds = h5d.create(f.id, ("src_" + s).encode(), TYPES[s], h5s.create_simple((N,)))
            write(ds, TYPES[s], vals(s))
        for d in {d for _, d in PAIRS + REFUSED}:
            f.create_dataset("bg_" + d, data=bg(d))
        for s, d in PAIRS + REFUSED:
            dcpl = h5p.create(h5p.DATASET_CREATE)
            dcpl.set_virtual(h5s.create_simple((N,)), b".", ("src_" + s).encode(),
                             h5s.create_simple((N,)))
            h5d.create(f.id, ("%s_as_%s" % (s, d)).encode(), TYPES[d], h5s.create_simple((N,)),
                       dcpl=dcpl)
        f.flush()
        for s, d in PAIRS:
            vds = h5d.open(f.id, ("%s_as_%s" % (s, d)).encode())
            r = h5d.create(f.id, ("ref_%s_as_%s" % (s, d)).encode(), TYPES[d],
                           h5s.create_simple((N,)))
            write(r, TYPES[d], read(vds, TYPES[d], N))
            for prefix, part in (("w", False), ("s", True)):
                written(f, "%s_%s_as_%s" % (prefix, s, d), s, d, part)


def check():
    with h5py.File(NAME, "r") as f, scratch() as g:
        for s, d in REFUSED:
            try:
                written(g, "refused_%s" % d, s, d, False)
            except Exception:
                pass
            else:
                raise AssertionError((h5py.version.hdf5_version, "not refused", s, d))
            vds = h5d.open(f.id, ("%s_as_%s" % (s, d)).encode())
            out = np.zeros(N * TYPES[d].get_size(), np.uint8)
            assert H5.H5Dread(vds.id, TYPES[d].id, 0, 0, 0, out.ctypes.data) < 0, (s, d)
        for s, d in PAIRS:
            vds = h5d.open(f.id, ("%s_as_%s" % (s, d)).encode())
            want = read(h5d.open(f.id, ("ref_%s_as_%s" % (s, d)).encode()), TYPES[d], N)
            assert (read(vds, TYPES[d], N) == want).all(), (h5py.version.hdf5_version, s, d)
            for prefix, part in (("w", False), ("s", True)):
                name = "%s_%s_as_%s" % (prefix, s, d)
                want = read(h5d.open(f.id, name.encode()), TYPES[d], N)
                got = written(g, name, s, d, part)
                assert (got == want).all(), (h5py.version.hdf5_version, name, got, want)


if sys.argv[1:2] != ["check"]:
    build()
check()

#!/usr/bin/env python3
"""Generate the fixture of `tests/compound_conversion.rs`: compound values
converted to another compound by libhdf5's H5T__conv_struct_opt, through a
virtual dataset and through H5Dwrite over stored data, whose bytes a member
the source lacks keeps (H5Tconv_compound.c, H5Dscatgath.c:752-756 at
eeba6ab8).

  compound_conversion.h5 (made by libhdf5):
    vals_<S>        u8: the images of N elements of S, its padding 0xaa
    bg_<D>          u8: the images of N elements of D, every byte nonzero
    src_<S>         type S holding vals_<S>
    <S>_as_<D>      virtual, type D, mapping all of src_<S>
    ref_<S>_as_<D>  type D: what libhdf5 reads from <S>_as_<D> into a zeroed D
    w_<S>_as_<D>    type D: bg_<D>, then vals_<S> written over all of it
    s_<S>_as_<D>    type D: bg_<D>, then vals_<S>[2:] written over [2:]
    a_xy_as_xyz     type xyz, chunked, fill bg_xyz[0], extended to N and then
                    written with vals_xy, as an append writes past the extent

xy_as_xstr pairs a member with one it has no conversion to; libhdf5 refuses
it, and it has no reference.

h5py's own conversion functions are unregistered first, and every H5Dread
and H5Dwrite that converts is called through ctypes, past h5py's compound
proxy, so that every result is libhdf5's.

Regenerate:  python3 gen_compound_conversion.py  (from this dir); check
another libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import ctypes
import re
import sys

import h5py
import numpy as np
from h5py import _conv, h5d, h5p, h5s, h5t

_conv.unregister_converters()
NAME = "compound_conversion.h5"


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


def string(size):
    t = h5t.C_S1.copy()
    t.set_size(size)
    return t


XY = [("x", 0, h5t.STD_I32LE), ("y", 8, h5t.IEEE_F64LE)]
TYPES = {
    "xy": compound(16, XY),
    "xy_decl": compound(16, XY[::-1]),
    "yx": compound(16, [("y", 0, h5t.IEEE_F64LE), ("x", 8, h5t.STD_I32LE)]),
    "xyz": compound(24, XY + [("z", 16, h5t.STD_I16LE)]),
    "x": compound(8, XY[:1]),
    "x_wide": compound(16, [("x", 0, h5t.STD_I64BE), ("y", 8, h5t.IEEE_F32LE)]),
    "ab": compound(2, [("a", 0, h5t.STD_U8LE), ("b", 1, h5t.STD_U8LE)]),
    "xstr": compound(4, [("x", 0, string(4))]),
}
TYPES["outer"] = compound(24, [("p", 0, TYPES["xy"]), ("q", 16, h5t.STD_U16LE)])
TYPES["outer2"] = compound(20, [("q", 0, h5t.STD_U32BE), ("p", 4, TYPES["x_wide"])])
PAIRS = [("xy", "yx"), ("xy", "xy_decl"), ("xy", "xyz"), ("xy", "x"), ("xy", "x_wide"),
         ("xy", "ab"), ("xyz", "xy"), ("outer", "outer2")]
REFUSED = [("xy", "xstr")]


def xy(i):
    return (np.int32(-7 + 3 * i).tobytes() + b"\xaa" * 4
            + np.float64(1.5 * i - 2.25).tobytes())


def vals(s):
    if s == "xy":
        out = [xy(i) for i in range(N)]
    elif s == "xyz":
        out = [xy(i) + np.int16(100 * i - 150).tobytes() + b"\xaa" * 6 for i in range(N)]
    elif s == "outer":
        out = [xy(i) + np.uint16(60000 + i).tobytes() + b"\xaa" * 6 for i in range(N)]
    return np.frombuffer(b"".join(out), np.uint8)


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


def appended(f, name):
    t = TYPES["xyz"]
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_chunk((2,))
    dcpl.set_fill_value(np.frombuffer(bg("xyz")[:24].tobytes(), t.dtype))
    ds = h5d.create(f.id, name.encode(), t, h5s.create_simple((0,), (h5s.UNLIMITED,)),
                    dcpl=dcpl)
    ds.set_extent((N,))
    write(ds, TYPES["xy"], vals("xy"))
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
        appended(f, "a_xy_as_xyz")


def check():
    with h5py.File(NAME, "r") as f, scratch() as g:
        for s, d in REFUSED:
            try:
                written(g, "refused", s, d, False)
            except Exception:
                pass
            else:
                raise AssertionError((h5py.version.hdf5_version, "not refused", s, d))
        for s, d in PAIRS:
            vds = h5d.open(f.id, ("%s_as_%s" % (s, d)).encode())
            want = read(h5d.open(f.id, ("ref_%s_as_%s" % (s, d)).encode()), TYPES[d], N)
            assert (read(vds, TYPES[d], N) == want).all(), (h5py.version.hdf5_version, s, d)
            for prefix, part in (("w", False), ("s", True)):
                name = "%s_%s_as_%s" % (prefix, s, d)
                want = read(h5d.open(f.id, name.encode()), TYPES[d], N)
                got = written(g, name, s, d, part)
                assert (got == want).all(), (h5py.version.hdf5_version, name, got, want)
        want = read(h5d.open(f.id, b"a_xy_as_xyz"), TYPES["xyz"], N)
        assert (appended(g, "a") == want).all(), (h5py.version.hdf5_version, "append")


if sys.argv[1:2] != ["check"]:
    build()
check()

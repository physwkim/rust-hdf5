#!/usr/bin/env python3
"""Generate the fixture of `tests/string_conversion.rs`: fixed strings
converted to fixed strings of another size or padding by libhdf5's
H5T__conv_s_s, alone and as compound members and array elements, through a
virtual dataset and through H5Dwrite over stored data (H5Tconv_string.c at
eeba6ab8).

  string_conversion.h5 (made by libhdf5):
    vals_<S>        u8: the images of N elements of S, any padding 0xaa
    bg_<D>          u8: the images of N elements of D, every byte nonzero
    src_<S>         type S holding vals_<S>
    <S>_as_<D>      virtual, type D, mapping all of src_<S>
    ref_<S>_as_<D>  type D: what libhdf5 reads from <S>_as_<D> into a zeroed D
    w_<S>_as_<D>    type D: bg_<D>, then vals_<S> written over all of it
    s_<S>_as_<D>    type D: bg_<D>, then vals_<S>[2:] written over [2:]

nt5_as_u_nt5 and u_nt5_as_nt5 pair an ASCII string with a UTF-8 one, which
libhdf5 refuses; they have no reference.

h5py's own conversion functions are unregistered first, and every H5Dread
and H5Dwrite that converts is called through ctypes, past h5py's compound
proxy, so that every result is libhdf5's.

Regenerate:  python3 gen_string_conversion.py  (from this dir); check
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
NAME = "string_conversion.h5"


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


def string(size, pad, utf8=False):
    t = h5t.C_S1.copy()
    t.set_size(size)
    t.set_strpad({"nt": h5t.STR_NULLTERM, "np": h5t.STR_NULLPAD, "sp": h5t.STR_SPACEPAD}[pad])
    if utf8:
        t.set_cset(h5t.CSET_UTF8)
    return t


TYPES = {
    "nt5": string(5, "nt"),
    "nt3": string(3, "nt"),
    "np8": string(8, "np"),
    "sp8": string(8, "sp"),
    "sp6": string(6, "sp"),
    "nt4": string(4, "nt"),
    "np6": string(6, "np"),
    "np4": string(4, "np"),
    "sp2": string(2, "sp"),
    "u_nt5": string(5, "nt", True),
    "u_sp7": string(7, "sp", True),
    "u_nt3": string(3, "nt", True),
    "c_str": compound(12, [("s", 0, string(5, "nt")), ("i", 8, h5t.STD_I32LE)]),
    "c_str2": compound(12, [("i", 0, h5t.STD_I32LE), ("s", 4, string(8, "sp"))]),
    "a_np3": h5t.array_create(string(3, "np"), (2,)),
    "a_sp5": h5t.array_create(string(5, "sp"), (2,)),
}
PAIRS = [("nt5", "nt3"), ("nt5", "np8"), ("nt5", "sp8"), ("sp6", "nt4"), ("sp6", "np6"),
         ("np4", "sp2"), ("u_nt5", "u_sp7"), ("u_nt5", "u_nt3"), ("c_str", "c_str2"),
         ("a_np3", "a_sp5")]
REFUSED = [("nt5", "u_nt5"), ("u_nt5", "nt5")]
TEXTS = {
    "nt5": [b"ab\0cd", b"abcde", b"\0bcde", b"a b  "],
    "sp6": [b"ab    ", b"a\0b   ", b"      ", b"abcdef"],
    "np4": [b"ab\0\0", b"abcd", b"\0\0\0\0", b"a\0c\0"],
    "u_nt5": [b"\xc3\xa9ab\0", b"\xe2\x82\xac\0\0", b"abcde", b"\xc3\xa9\xc3\xa9\xc3"],
    "a_np3": [b"ab\0", b"xyz", b"\0\0\0", b"a\0b", b"  a", b"q\0\0", b"abc", b"\0bc"],
}


def vals(s):
    if s == "c_str":
        out = b"".join(t + b"\xaa" * 3 + np.int32(-5 + 7 * i).tobytes()
                       for i, t in enumerate(TEXTS["nt5"]))
    else:
        out = b"".join(TEXTS[s])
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

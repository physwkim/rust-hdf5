#!/usr/bin/env python3
"""Generate the fixture of `tests/enum_conversion.rs`: enum values converted
to another enum by libhdf5's H5T__conv_enum, through a virtual dataset and
through H5Dwrite, and the pairs H5T_path_find takes as no conversion
(H5T.c:5794-5797, H5Tconv_enum.c at eeba6ab8).

  enum_conversion.h5 (made by libhdf5):
    src_<S>      type S holding the values of S (its members and others)
    vals_<S>     the same values as S's base integer type
    <S>_as_<D>   virtual, type D, mapping all of src_<S>
    ref_<S>_as_<D>  type D: what libhdf5 reads from <S>_as_<D> into D
    w_<S>_as_<D>    type D: src_<S>'s values written with memory type S

abcd_as_abc maps an enum of four members onto one of three, which libhdf5
converts by reading past the destination's members; it has no reference.

h5py's own conversion functions are unregistered first, so that every result
is libhdf5's.

Regenerate:  python3 gen_enum_conversion.py  (from this dir); check another
libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import sys

import h5py
import numpy as np
from h5py import _conv, h5d, h5p, h5s, h5t

_conv.unregister_converters()
NAME = "enum_conversion.h5"

ENUMS = {
    "bool_u8": (h5t.STD_U8LE, [("FALSE", 0), ("TRUE", 1)]),
    "bool_i8": (h5t.STD_I8LE, [("FALSE", 0), ("TRUE", 1)]),
    "abc": (h5t.STD_I16LE, [("a", 1), ("b", 2), ("c", 3)]),
    "cba": (h5t.STD_I16LE, [("c", 3), ("b", 2), ("a", 1)]),
    "abcd": (h5t.STD_I16LE, [("a", 1), ("b", 2), ("c", 3), ("d", 4)]),
    "a_aa_b": (h5t.STD_I32BE, [("a", 10), ("aa", 20), ("b", 30), ("c", 40)]),
    "xyz": (h5t.STD_U8LE, [("x", 7), ("y", 8), ("z", 9)]),
    "sparse": (h5t.STD_I32LE, [("c", 1000000), ("a", -1000), ("b", 7)]),
    "pqrs": (h5t.STD_U64BE, [("p", 1), ("q", 2), ("r", 3), ("s", 4)]),
}
VALUES = {
    "bool_u8": [0, 1, 2, 200],
    "abc": [1, 2, 3, 0, 4, 5, -1],
    "abcd": [1, 2, 3, 4, 0],
    "xyz": [7, 8, 9, 0, 10, 255],
    "sparse": [-1000, 7, 1000000, 0, 8, -1],
}
PAIRS = [("bool_u8", "bool_i8"), ("abc", "cba"), ("abc", "abcd"), ("abc", "a_aa_b"),
         ("abc", "xyz"), ("sparse", "abc"), ("xyz", "pqrs")]
UNREFERENCED = [("abcd", "abc")]
NUMPY = {1: np.int8, 2: np.int16, 4: np.int32, 8: np.int64}


def enum(name):
    base, members = ENUMS[name]
    t = h5t.enum_create(base)
    for n, v in members:
        t.enum_insert(n.encode(), v)
    return t


def values(name):
    base = ENUMS[name][0]
    signed = base.get_sign() == h5t.SGN_2
    np_type = np.dtype(NUMPY[base.get_size()]) if signed else np.dtype(
        "u%d" % base.get_size())
    return np.array(VALUES[name], dtype=object).astype(np_type)


def image(name):
    """VALUES[name] as stored by ENUMS[name]'s base."""
    base = ENUMS[name][0]
    vs = values(name)
    out = vs.astype(vs.dtype.newbyteorder(">" if base.get_order() == h5t.ORDER_BE else "<"))
    return np.frombuffer(out.tobytes(), np.uint8)


def read(d, mtype, n):
    out = np.zeros(n * mtype.get_size(), np.uint8)
    d.read(h5s.ALL, h5s.ALL, out, mtype=mtype)
    return out


def written(s, d):
    n = len(VALUES[s])
    with h5py.File("scratch", "w", driver="core", backing_store=False, libver="latest") as g:
        ds = h5d.create(g.id, b"d", enum(d), h5s.create_simple((n,)))
        ds.write(h5s.ALL, h5s.ALL, image(s), mtype=enum(s))
        return read(ds, enum(d), n)


def build():
    with h5py.File(NAME, "w", libver="latest") as f:
        for s in VALUES:
            n = len(VALUES[s])
            d = h5d.create(f.id, ("src_" + s).encode(), enum(s), h5s.create_simple((n,)))
            d.write(h5s.ALL, h5s.ALL, image(s), mtype=enum(s))
            f.create_dataset("vals_" + s, data=values(s))
        for s, d in PAIRS + UNREFERENCED:
            n = len(VALUES[s])
            dcpl = h5p.create(h5p.DATASET_CREATE)
            dcpl.set_virtual(h5s.create_simple((n,)), b".", ("src_" + s).encode(),
                             h5s.create_simple((n,)))
            h5d.create(f.id, ("%s_as_%s" % (s, d)).encode(), enum(d), h5s.create_simple((n,)),
                       dcpl=dcpl)
        f.flush()
        for s, d in PAIRS:
            n = len(VALUES[s])
            vds = h5d.open(f.id, ("%s_as_%s" % (s, d)).encode())
            for prefix, got in (("ref", read(vds, enum(d), n)), ("w", written(s, d))):
                r = h5d.create(f.id, ("%s_%s_as_%s" % (prefix, s, d)).encode(), enum(d),
                               h5s.create_simple((n,)))
                r.write(h5s.ALL, h5s.ALL, got, mtype=enum(d))


def check():
    with h5py.File(NAME, "r") as f:
        for s, d in PAIRS:
            n = len(VALUES[s])
            vds = h5d.open(f.id, ("%s_as_%s" % (s, d)).encode())
            for prefix, got in (("ref", read(vds, enum(d), n)), ("w", written(s, d))):
                want = read(h5d.open(f.id, ("%s_%s_as_%s" % (prefix, s, d)).encode()),
                            enum(d), n)
                assert (got == want).all(), (h5py.version.hdf5_version, prefix, s, d, got)


if sys.argv[1:2] != ["check"]:
    build()
check()

#!/usr/bin/env python3
"""Generate the fixture of `tests/vds_int_order.rs`: virtual datasets of an
integer type over an integer source of the same size in the other byte order.
libhdf5 converts such a pair by reversing each element's bytes,
H5T__conv_order, whatever their sign or precision, when both sit at bit
offset 0 (H5Tconv.c:300-347, H5T.c:1470-1471 at eeba6ab8); any other pair
takes H5T__conv_i_i, which clamps. An enum takes its base's path.

  vds_int_order.h5 (made by libhdf5):
    src_<T>          the patterns of type T stored as type T
    <S>_as_<V>       virtual, type V, mapping all of src_<S>
    ref_<S>_as_<V>   type V: what libhdf5 reads from <S>_as_<V> into V
    wide_<S>_as_<V>  what libhdf5 reads from <S>_as_<V> into a native int64
                     or uint64, each source element converted straight to it

Every read is one element per H5Dread.

Regenerate:  python3 gen_vds_int_order.py  (from this dir); check another
libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import sys

import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t


def int_type(base, precision=None, offset=0):
    t = base.copy()
    if precision is not None:
        t.set_precision(precision)
        t.set_offset(offset)
    return t


def enum(base):
    t = h5t.enum_create(base)
    t.enum_insert(b"a", 1)
    t.enum_insert(b"b", -2)
    return t


TYPES = {
    "i8": h5t.STD_I8LE, "u8": h5t.STD_U8LE, "i8be": h5t.STD_I8BE,
    "i16": h5t.STD_I16LE, "i16be": h5t.STD_I16BE,
    "i32": h5t.STD_I32LE, "u32": h5t.STD_U32LE, "i32be": h5t.STD_I32BE, "u32be": h5t.STD_U32BE,
    "i64": h5t.STD_I64LE, "u64be": h5t.STD_U64BE,
    "p12le": int_type(h5t.STD_U16LE, 12), "p12be": int_type(h5t.STD_I16BE, 12),
    "o4be": int_type(h5t.STD_I16BE, 12, 4),
    "e32be": enum(h5t.STD_I32BE),
}
PAIRS = [
    ("i32be", "u32"), ("u32", "i32be"), ("i32", "u32be"), ("i64", "u64be"),
    ("i16", "p12be"), ("p12le", "i16be"), ("p12be", "p12le"),
    ("i8be", "u8"), ("u8", "i8be"),
    ("e32be", "u32"),
    # Same order, or a bit offset: H5T__conv_i_i, which clamps.
    ("i32", "u32"), ("o4be", "i16"), ("i16", "o4be"), ("i32be", "i16"),
]


def wide(v):
    return h5t.NATIVE_INT64 if TYPES[v].get_sign() == h5t.SGN_2 else h5t.NATIVE_UINT64


def patterns(name):
    t = TYPES[name]
    n = t.get_size() * 8
    vs = {0, 1, 2, 0x7f, 0x80, 0xff, 0x100, 0xfff, 0x1000, 0x7fff, 0x8000, 0xffff,
          0x10000, 0x7fffffff, 0x80000000, 0xffffffff, (1 << 63) - 1, 1 << 63, (1 << 64) - 1,
          0x0123456789abcdef, 0xfedcba9876543210}
    vs |= {v ^ ((1 << 64) - 1) for v in list(vs)}
    return sorted({v & ((1 << n) - 1) for v in vs})


def stored(name, bits):
    t = TYPES[name]
    le = bits.to_bytes(t.get_size(), "little")
    if isinstance(t, h5t.TypeEnumID):
        t = t.get_super()
    return le[::-1] if t.get_order() == h5t.ORDER_BE else le


def elementwise(d, mtype, n):
    sz = mtype.get_size()
    out = np.zeros(n * sz, np.uint8)
    one = np.zeros(sz, np.uint8)
    mspace = h5s.create_simple((1,))
    for i in range(n):
        fspace = d.get_space()
        fspace.select_hyperslab((i,), (1,))
        d.read(mspace, fspace, one, mtype=mtype)
        out[i * sz:(i + 1) * sz] = one
    return out


def build():
    with h5py.File("vds_int_order.h5", "w", libver="latest") as f:
        for name, t in TYPES.items():
            ps = patterns(name)
            d = h5d.create(f.id, ("src_" + name).encode(), t, h5s.create_simple((len(ps),)))
            image = b"".join(stored(name, b) for b in ps)
            d.write(h5s.ALL, h5s.ALL, np.frombuffer(image, np.uint8), mtype=t)
        for s, v in PAIRS:
            n = len(patterns(s))
            dcpl = h5p.create(h5p.DATASET_CREATE)
            dcpl.set_virtual(h5s.create_simple((n,)), b".", ("src_" + s).encode(),
                             h5s.create_simple((n,)))
            h5d.create(f.id, ("%s_as_%s" % (s, v)).encode(), TYPES[v],
                       h5s.create_simple((n,)), dcpl=dcpl)
        f.flush()
        for s, v in PAIRS:
            n = len(patterns(s))
            d = h5d.open(f.id, ("%s_as_%s" % (s, v)).encode())
            for prefix, mtype in (("ref", TYPES[v]), ("wide", wide(v))):
                r = h5d.create(f.id, ("%s_%s_as_%s" % (prefix, s, v)).encode(), mtype,
                               h5s.create_simple((n,)))
                r.write(h5s.ALL, h5s.ALL, elementwise(d, mtype, n), mtype=mtype)


def check():
    with h5py.File("vds_int_order.h5", "r") as f:
        for s, v in PAIRS:
            n = len(patterns(s))
            d = h5d.open(f.id, ("%s_as_%s" % (s, v)).encode())
            for prefix, mtype in (("ref", TYPES[v]), ("wide", wide(v))):
                want = np.zeros(n * mtype.get_size(), np.uint8)
                h5d.open(f.id, ("%s_%s_as_%s" % (prefix, s, v)).encode()).read(
                    h5s.ALL, h5s.ALL, want, mtype=mtype)
                assert (elementwise(d, mtype, n) == want).all(), (
                    h5py.version.hdf5_version, prefix, s, v)


if sys.argv[1:2] != ["check"]:
    build()
check()

#!/usr/bin/env python3
"""Generate the fixture of `tests/vds_int_float.rs`: virtual datasets over an
integer source with a float type, and over a float source with an integer
type, where libhdf5 has no hard conversion between the two: one of them is
not native. libhdf5 converts each element with H5T__conv_i_f or H5T__conv_f_i
(H5T.c:1460-1464 at eeba6ab8).

  vds_int_float.h5 (made by libhdf5):
    src_<T>          the patterns of type T stored as type T
    <S>_as_<V>       virtual, type V, mapping all of src_<S>
    ref_<S>_as_<V>   type V: what libhdf5 reads from <S>_as_<V> into V
    wide_<S>_as_<V>  what libhdf5 reads from <S>_as_<V> into a native int64,
                     uint64 or double, each source element converted straight
                     to it, whatever V: for V i32 and u32 over a source no
                     native float, and V vaxf over each integer source
    msbset_as_i32,   reads libhdf5 refuses: a normalized value of an
    i32_as_msbset    H5T_NORM_MSBSET float, a nonzero integer into one

Every read is one element per H5Dread, so that 1.14.6 carries no state from
one element to the next.

Regenerate:  python3 gen_vds_int_float.py  (from this dir); check another
libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import random
import sys

import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t

NAME = "vds_int_float.h5"
PRE = h5t.STD_I32LE.encode()[:2]


def msg(flags0, size, sign, epos, esize, mpos, msize, ebias, offset=0, precision=None):
    precision = size * 8 if precision is None else precision
    return bytes([0x11, flags0, sign, 0, size, 0, 0, 0]) + offset.to_bytes(
        2, "little") + precision.to_bytes(2, "little") + bytes(
        [epos, esize, mpos, msize]) + ebias.to_bytes(4, "little")


FLOATS = {
    "f16": msg(0x20, 2, 15, 10, 5, 0, 10, 15),
    "f32": msg(0x20, 4, 31, 23, 8, 0, 23, 127),
    "f64": msg(0x20, 8, 63, 52, 11, 0, 52, 1023),
    "f16be": msg(0x21, 2, 15, 10, 5, 0, 10, 15),
    "f32be": msg(0x21, 4, 31, 23, 8, 0, 23, 127),
    "f64be": msg(0x21, 8, 63, 52, 11, 0, 52, 1023),
    "vaxf": msg(0x61, 4, 31, 23, 8, 0, 23, 0x81),
    "vaxd": msg(0x61, 8, 63, 55, 8, 0, 55, 0x81),
    "none4": msg(0x00, 4, 31, 23, 8, 0, 23, 127),
    "padded4": msg(0x2E, 4, 27, 19, 8, 4, 15, 127, offset=4, precision=24),
    "msbset": msg(0x10, 4, 31, 23, 8, 0, 23, 127),
}


def int_type(base, precision=None, offset=0, pad=h5t.PAD_ZERO):
    t = base.copy()
    if precision is not None:
        t.set_precision(precision)
        t.set_offset(offset)
        t.set_pad(pad, pad)
    return t


INTS = {
    "i8": h5t.STD_I8LE, "u8": h5t.STD_U8LE, "i16": h5t.STD_I16LE, "u16": h5t.STD_U16LE,
    "i32": h5t.STD_I32LE, "u32": h5t.STD_U32LE, "i64": h5t.STD_I64LE, "u64": h5t.STD_U64LE,
    "i32be": h5t.STD_I32BE, "u16be": h5t.STD_U16BE, "i64be": h5t.STD_I64BE,
    "i16o3p10": int_type(h5t.STD_I16LE, 10, 3, h5t.PAD_ONE),
    "u32o5p20": int_type(h5t.STD_U32LE, 20, 5),
}
SOFT_FLOATS = ["f16be", "f32be", "f64be", "vaxf", "vaxd", "none4", "padded4"]
NATIVE_FLOATS = ["f16", "f32", "f64"]
NATIVE_INTS = ["i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"]
OTHER_INTS = ["i32be", "u16be", "i64be", "i16o3p10", "u32o5p20"]
PAIRS = [(s, v) for s in SOFT_FLOATS for v in NATIVE_INTS + OTHER_INTS]
PAIRS += [(s, v) for s in NATIVE_FLOATS for v in OTHER_INTS]
PAIRS += [(s, v) for s in NATIVE_INTS + OTHER_INTS for v in SOFT_FLOATS]
PAIRS += [(s, v) for s in OTHER_INTS for v in NATIVE_FLOATS]
REFUSED = [("msbset", "i32"), ("i32", "msbset")]


def dtype(name):
    return h5t.decode(PRE + FLOATS[name]) if name in FLOATS else INTS[name]


def size(name):
    return dtype(name).get_size()


def wide(s, v):
    """The native type `<S>_as_<V>` is read into for `wide_`, if any."""
    if s in SOFT_FLOATS and v in ("i32", "u32"):
        return h5t.NATIVE_INT64 if v == "i32" else h5t.NATIVE_UINT64
    if s in INTS and v == "vaxf":
        return h5t.NATIVE_DOUBLE
    return None


def float_patterns(name):
    m = FLOATS[name]
    sz, sign, epos, esize, mpos, msize = m[4], m[2], m[12], m[13], m[14], m[15]
    rnd = random.Random(sum(map(ord, name)))
    emax, mall = (1 << esize) - 1, (1 << msize) - 1
    ps = set()
    for s in (0, 1):
        for e in (0, 1, 2, emax // 2, emax - 1, emax):
            for mm in (0, 1, 1 << (msize - 1), mall, mall >> 1, rnd.getrandbits(msize)):
                ps.add((s << sign) | (e << epos) | (mm << mpos))
    # Values about each integer boundary, as libhdf5 converts them from
    # double into this layout.
    values = [0.25, 0.5, 0.75, 1.0, 1.5, 2.5, 3.5, 127.5, 128.0, 129.0, 255.5, 256.0,
              32767.0, 32768.0, 32769.0, 65504.0, 65535.0, 65536.0, 1e6, 2.0 ** 31 - 1,
              2.0 ** 31, 2.0 ** 32, 2.0 ** 53 + 2, 2.0 ** 63, 2.0 ** 64, 1e30, 1e300]
    for v in values + [rnd.uniform(-1e5, 1e5) for _ in range(16)]:
        for x in (v, -v):
            buf = np.zeros(8, np.uint8)
            buf[:8] = np.frombuffer(np.float64(x).tobytes(), np.uint8)
            h5t.convert(h5t.NATIVE_DOUBLE, dtype(name), 1, buf)
            ps.add(load(name, bytes(buf[:sz])))
    while len(ps) < 160:
        ps.add(rnd.getrandbits(sz * 8))
    return sorted(ps)


def int_patterns(name):
    t = INTS[name]
    prec, signed = t.get_precision(), t.get_sign() == h5t.SGN_2
    lo, hi = (-(1 << (prec - 1)), (1 << (prec - 1)) - 1) if signed else (0, (1 << prec) - 1)
    rnd = random.Random(sum(map(ord, name)))
    vs = {0, 1, 2, 3, 5, 7, lo, hi, lo + 1, hi - 1, 65504, 65505, 65519, 65520, 65535,
          65536, 98304, 2 ** 24 + 1, 2 ** 24 + 3, 2 ** 53 + 1, 2 ** 53 + 3,
          2 ** 60 + 2 ** 36 + 1}
    for k in [k for k in range(1, 17)] + [23, 24, 25, 31, 32, 33, 52, 53, 54, 62, 63, 64]:
        vs |= {2 ** k, 2 ** k - 1, 2 ** k + 1}
    vs |= {rnd.randint(lo, hi) for _ in range(24)}
    vs = {x for v in vs for x in (v, -v)}
    return sorted(v for v in vs if lo <= v <= hi)


def int_bits(name, v):
    t = INTS[name]
    prec, offset = t.get_precision(), t.get_offset()
    lsb, msb = t.get_pad()
    bits = (v & ((1 << prec) - 1)) << offset
    if lsb == h5t.PAD_ONE:
        bits |= (1 << offset) - 1
    if msb == h5t.PAD_ONE:
        bits |= ((1 << (t.get_size() * 8)) - 1) & ~((1 << (offset + prec)) - 1)
    return bits


def store(name, bits):
    """The stored bytes of the little-endian bit pattern `bits` of type
    `name`: big-endian ones reversed, VAX floats' 16-bit words most
    significant first."""
    le = bits.to_bytes(size(name), "little")
    order = dtype(name).get_order()
    if order == h5t.ORDER_BE:
        return le[::-1]
    if order == h5t.ORDER_VAX:
        return b"".join(reversed([le[i:i + 2] for i in range(0, len(le), 2)]))
    return le


def load(name, raw):
    order = dtype(name).get_order()
    if order == h5t.ORDER_BE:
        raw = raw[::-1]
    elif order == h5t.ORDER_VAX:
        raw = b"".join(reversed([raw[i:i + 2] for i in range(0, len(raw), 2)]))
    return int.from_bytes(raw, "little")


def source(name):
    if name in FLOATS:
        return b"".join(store(name, b) for b in float_patterns(name))
    return b"".join(store(name, int_bits(name, v)) for v in int_patterns(name))


def elementwise(d, mtype, n):
    """`d` read into `mtype` one element per H5Dread, as bytes."""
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


def count(name):
    return len(source(name)) // size(name)


def build():
    with h5py.File(NAME, "w", libver="latest") as f:
        for name in list(FLOATS) + list(INTS):
            n = count(name)
            d = h5d.create(f.id, ("src_" + name).encode(), dtype(name),
                           h5s.create_simple((n,)))
            d.write(h5s.ALL, h5s.ALL, np.frombuffer(source(name), np.uint8), mtype=dtype(name))
        for s, v in PAIRS + REFUSED:
            n = count(s)
            dcpl = h5p.create(h5p.DATASET_CREATE)
            dcpl.set_virtual(h5s.create_simple((n,)), b".", ("src_" + s).encode(),
                             h5s.create_simple((n,)))
            h5d.create(f.id, ("%s_as_%s" % (s, v)).encode(), dtype(v),
                       h5s.create_simple((n,)), dcpl=dcpl)
        f.flush()
        for s, v in PAIRS:
            n = count(s)
            d = h5d.open(f.id, ("%s_as_%s" % (s, v)).encode())
            r = h5d.create(f.id, ("ref_%s_as_%s" % (s, v)).encode(), dtype(v),
                           h5s.create_simple((n,)))
            r.write(h5s.ALL, h5s.ALL, elementwise(d, dtype(v), n), mtype=dtype(v))
            if wide(s, v) is not None:
                w = h5d.create(f.id, ("wide_%s_as_%s" % (s, v)).encode(), wide(s, v),
                               h5s.create_simple((n,)))
                w.write(h5s.ALL, h5s.ALL, elementwise(d, wide(s, v), n), mtype=wide(s, v))


def check(path):
    with h5py.File(path, "r") as f:
        for s, v in PAIRS:
            n = count(s)
            d = h5d.open(f.id, ("%s_as_%s" % (s, v)).encode())
            for prefix, mtype in (("ref", dtype(v)), ("wide", wide(s, v))):
                if mtype is None:
                    continue
                want = np.zeros(n * mtype.get_size(), np.uint8)
                h5d.open(f.id, ("%s_%s_as_%s" % (prefix, s, v)).encode()).read(
                    h5s.ALL, h5s.ALL, want, mtype=mtype)
                got = elementwise(d, mtype, n)
                assert (got == want).all(), (h5py.version.hdf5_version, prefix, s, v)
        for s, v in REFUSED:
            d = h5d.open(f.id, ("%s_as_%s" % (s, v)).encode())
            try:
                d.read(h5s.ALL, h5s.ALL, np.zeros(count(s) * size(v), np.uint8), mtype=dtype(v))
            except Exception as e:
                assert "normalization method not implemented yet" in str(e), e
            else:
                raise AssertionError("libhdf5 read %s_as_%s" % (s, v))


if sys.argv[1:2] != ["check"]:
    build()
check(NAME)

#!/usr/bin/env python3
"""Generate the fixture of `tests/vds_soft_float.rs`: virtual datasets whose
source and virtual types are floats of different layouts, at least one of
them one no Rust float has (VAX, normalization none, padded). libhdf5 converts
each source element to the memory type with H5T__conv_f_f
(H5D__virtual_read_one_src, H5Dvirtual.c:3298 at eeba6ab8).

  vds_soft_float.h5 (made by libhdf5):
    src_<T>          the bit patterns of PATTERNS(T) stored as type T
    <S>_as_<V>       virtual, type V, mapping all of src_<S>
    ref_<S>_as_<V>   type V: what libhdf5 reads from <S>_as_<V> into V,
                     one element per H5Dread, so that 1.14.6 carries no
                     state from one element to the next (H5Tconv_float.c:70
                     at hdf5_1.14.6)
    f64_<S>_as_<V>   for V of a layout no Rust float has: what libhdf5 reads
                     from <S>_as_<V> into a native double, each source
                     element converted straight to it, one element per
                     H5Dread
    msbset_as_f64    virtual f64 over src_msbset, normalized values a
                     whole read of which libhdf5 refuses

Regenerate:  python3 gen_vds_soft_float.py  (from this dir); check another
libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import random
import sys

import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t

NAME = "vds_soft_float.h5"
PRE = h5t.STD_I32LE.encode()[:2]


def msg(flags0, size, sign, epos, esize, mpos, msize, ebias, offset=0, precision=None):
    precision = size * 8 if precision is None else precision
    return bytes([0x11, flags0, sign, 0, size, 0, 0, 0]) + offset.to_bytes(
        2, "little") + precision.to_bytes(2, "little") + bytes(
        [epos, esize, mpos, msize]) + ebias.to_bytes(4, "little")


# Each type's datatype message; field positions count from bit 0 of the
# element, the padded type's included.
TYPES = {
    "f32": msg(0x20, 4, 31, 23, 8, 0, 23, 127),
    "f64": msg(0x20, 8, 63, 52, 11, 0, 52, 1023),
    "vaxf": msg(0x61, 4, 31, 23, 8, 0, 23, 0x81),
    "vaxg": msg(0x61, 8, 63, 52, 11, 0, 52, 0x401),
    "vaxd": msg(0x61, 8, 63, 55, 8, 0, 55, 0x81),
    "vaxf_none": msg(0x41, 4, 31, 23, 8, 0, 23, 0x81),
    "none4": msg(0x00, 4, 31, 23, 8, 0, 23, 127),
    "none8": msg(0x00, 8, 63, 52, 11, 0, 52, 1023),
    "padded4": msg(0x2E, 4, 27, 19, 8, 4, 15, 127, offset=4, precision=24),
    "msbset": msg(0x10, 4, 31, 23, 8, 0, 23, 127),
}
SOFT = ["vaxf", "vaxg", "vaxd", "vaxf_none", "none4", "none8", "padded4"]
PAIRS = [(s, v) for s in SOFT for v in ("f64", "f32")]
PAIRS += [(s, v) for v in SOFT for s in ("f64", "f32")]
PAIRS += [("vaxf", "vaxg"), ("vaxd", "none8"), ("none4", "vaxf"), ("padded4", "none8")]


def dtype(name):
    return h5t.decode(PRE + TYPES[name])


def fields(name):
    m = TYPES[name]
    size = m[4]
    return size, m[2], m[12], m[13], m[15]  # size, sign, epos, esize, msize


def patterns(name):
    size, sign, epos, esize, msize = fields(name)
    rnd = random.Random(sum(map(ord, name)))
    emax, mall = (1 << esize) - 1, (1 << msize) - 1
    ps = set()
    for s in (0, 1):
        for e in (0, 1, 2, emax // 2, emax - 1, emax):
            for m in (0, 1, 1 << (msize - 1), mall, mall >> 1, rnd.getrandbits(msize)):
                ps.add((s << sign) | (e << epos) | m << TYPES[name][14])
    while len(ps) < 160:
        ps.add(rnd.getrandbits(size * 8))
    return sorted(ps)


def image(name, bits):
    """The stored bytes of the little-endian bit patterns `bits` in type
    `name`: VAX floats store their 16-bit words most significant first."""
    size = fields(name)[0]
    vax = TYPES[name][1] & 0x41 == 0x41
    out = b""
    for b in bits:
        le = b.to_bytes(size, "little")
        out += b"".join(reversed([le[i:i + 2] for i in range(0, size, 2)])) if vax else le
    return np.frombuffer(out, dtype="u%d" % size)


def elementwise(d, mtype, size, n):
    """`d` read into `mtype` one element per H5Dread."""
    out = np.zeros(n, dtype="u%d" % size)
    one = np.zeros(1, dtype="u%d" % size)
    mspace = h5s.create_simple((1,))
    for i in range(n):
        fspace = d.get_space()
        fspace.select_hyperslab((i,), (1,))
        d.read(mspace, fspace, one, mtype=mtype)
        out[i] = one[0]
    return out


def build():
    with h5py.File(NAME, "w", libver="latest") as f:
        for name in TYPES:
            ps = patterns(name)
            d = h5d.create(f.id, ("src_" + name).encode(), dtype(name),
                           h5s.create_simple((len(ps),)))
            d.write(h5s.ALL, h5s.ALL, image(name, ps), mtype=dtype(name))
        for s, v in PAIRS + [("msbset", "f64")]:
            n = len(patterns(s))
            dcpl = h5p.create(h5p.DATASET_CREATE)
            dcpl.set_virtual(h5s.create_simple((n,)), b".", ("src_" + s).encode(),
                             h5s.create_simple((n,)))
            name = ("%s_as_%s" % (s, v)).encode()
            h5d.create(f.id, name, dtype(v), h5s.create_simple((n,)), dcpl=dcpl)
        f.flush()
        for s, v in PAIRS:
            n = len(patterns(s))
            d = h5d.open(f.id, ("%s_as_%s" % (s, v)).encode())
            ref = elementwise(d, dtype(v), fields(v)[0], n)
            r = h5d.create(f.id, ("ref_%s_as_%s" % (s, v)).encode(), dtype(v),
                           h5s.create_simple((n,)))
            r.write(h5s.ALL, h5s.ALL, ref, mtype=dtype(v))
            if v in SOFT:
                wide = elementwise(d, h5t.NATIVE_DOUBLE, 8, n)
                f.create_dataset("f64_%s_as_%s" % (s, v), data=wide.view("<f8"))


def check(path):
    with h5py.File(path, "r") as f:
        for s, v in PAIRS:
            n = len(patterns(s))
            d = h5d.open(f.id, ("%s_as_%s" % (s, v)).encode())
            got = elementwise(d, dtype(v), fields(v)[0], n)
            want = np.zeros(n, dtype="u%d" % fields(v)[0])
            h5d.open(f.id, ("ref_%s_as_%s" % (s, v)).encode()).read(
                h5s.ALL, h5s.ALL, want, mtype=dtype(v))
            assert (got == want).all(), (h5py.version.hdf5_version, s, v)
            if v in SOFT:
                wide = elementwise(d, h5t.NATIVE_DOUBLE, 8, n)
                want = f["f64_%s_as_%s" % (s, v)][...].view("<u8")
                assert (wide == want).all(), (h5py.version.hdf5_version, s, v)
        d = h5d.open(f.id, b"msbset_as_f64")
        try:
            d.read(h5s.ALL, h5s.ALL, np.zeros(len(patterns("msbset"))), mtype=h5t.NATIVE_DOUBLE)
        except Exception as e:
            assert "normalization method not implemented yet" in str(e), e
        else:
            raise AssertionError("libhdf5 read msbset_as_f64")


if sys.argv[1:2] != ["check"]:
    build()
check(NAME)

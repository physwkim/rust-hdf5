#!/usr/bin/env python3
"""Generate the fixture of `tests/float_paths.rs`: IEEE binary16, binary32
and binary64 in either byte order, and a binary32 whose pad fields are not the
native one's, converted to one another by a virtual dataset (each source
element to the memory type: H5D__virtual_read_one_src, H5Dvirtual.c:3298 at
eeba6ab8) and to a native float or double by a typed read. libhdf5 takes the
path H5T_path_find picks: a hard C cast between two native floats (H5T.c:
1504-1527; these builds define H5_HAVE__FLOAT16), a byte swap between two that
differ in byte order alone (H5T__conv_order), H5T__conv_f_f between any others.

  float_paths.h5 (made by libhdf5):
    src_<T>          the values of values(T) stored as type T, with an
                     attribute "a" holding the same
    <S>_as_<V>       virtual, type V, mapping all of src_<S>
    ref_<S>_as_<V>   type V: what libhdf5 reads from <S>_as_<V> into V
    typed_<T>_<M>    what libhdf5 reads from src_<T> into the native M
                     (f32 or f64); the attribute reads the same
  Every reference is read one element per H5Dread, so that 1.14.6 carries no
  state from one element to the next (H5Tconv_float.c:70 at hdf5_1.14.6).

Regenerate:  python3 gen_float_paths.py  (from this dir); check another
libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import random
import sys

import h5py
import numpy as np
from h5py import h5a, h5d, h5p, h5s, h5t

NAME = "float_paths.h5"
TYPES = {"f16": "<f2", "f16be": ">f2", "f32": "<f4", "f32be": ">f4", "f64": "<f8",
         "f64be": ">f8", "f32pad": "<f4"}
PAIRS = [(s, v) for s in TYPES for v in TYPES if s != v]
NATIVE = {"f32": (h5t.NATIVE_FLOAT, "<f4"), "f64": (h5t.NATIVE_DOUBLE, "<f8")}
TYPED = [(s, m) for s in TYPES for m in NATIVE if not (s.startswith("f64") and m == "f32")]
N = 160


def bits(width, nans):
    """NaN patterns of a `width`-bit float: quiet and signaling, with and
    without payload, both signs."""
    m = width - {16: 6, 32: 9, 64: 12}[width]
    top = ((1 << (width - m - 1)) - 1) << m
    sign = 1 << (width - 1)
    return [top | 1, top | (1 << (m - 1)), top | (1 << (m - 1)) | 0x123,
            sign | top | (1 << (m - 2)) | 5, top | ((1 << m) - 1)][:nans]


def values(name):
    """Every class of pattern of the type, and values that round, tie,
    overflow and underflow when narrowed to each narrower type."""
    rnd = random.Random(sum(map(ord, name)))
    width = int(TYPES[name][2]) * 8
    out = np.zeros(0, TYPES[name].replace(">", "<"))
    if width == 16:
        pats = {0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0x7bff, 0x7c00, 0xfc00}
        pats.update(bits(16, 5))
        while len(pats) < N:
            pats.add(rnd.getrandbits(16))
        out = np.array(sorted(pats), "<u2").view("<f2")
    else:
        f = [0.0, -0.0, 1.0, 65504.0, 65519.99, 65520.0, -65520.0, 1e5, 2.0 ** -24,
             2.0 ** -25, 2.0 ** -25 * (1 + 2.0 ** -20), 2.0 ** -26, 6.1e-5, 1 + 2.0 ** -11,
             1 + 3 * 2.0 ** -11, float("inf"), float("-inf")]
        if width == 64:
            fmax = float(np.finfo(np.float32).max)
            f += [fmax, fmax * (1 + 2.0 ** -26), np.nextafter(fmax * (1 + 2.0 ** -24), 0),
                  fmax * (1 + 2.0 ** -24), -fmax * (1 + 2.0 ** -25), 1e300, 1 + 2.0 ** -24,
                  1 + 3 * 2.0 ** -24, 2.0 ** -150, 2.0 ** -149 * 1.5, 1e-310]
        out = np.array(f, "<f%d" % (width // 8))
        nan = np.array(bits(width, 5), "<u%d" % (width // 8)).view(out.dtype)
        rest = [rnd.getrandbits(width) for _ in range(N - len(out) - len(nan))]
        raw = np.array(rest, "<u%d" % (width // 8)).view(out.dtype)
        mid = [rnd.uniform(-70000, 70000) for _ in range(len(raw) // 2)]
        raw[: len(mid)] = mid
        out = np.concatenate([out, nan, raw])
    return out.astype(TYPES[name])


def htype(name):
    t = h5t.py_create(np.dtype(TYPES[name])).copy()
    if name == "f32pad":
        t.set_pad(h5t.PAD_ONE, h5t.PAD_ONE)
    return t


def elementwise(d, mtype, n):
    """`d` read into `mtype` one element per H5Dread, as raw bytes."""
    size = mtype.get_size()
    out = np.zeros((n, size), "u1")
    one = np.zeros((1, size), "u1")
    mspace = h5s.create_simple((1,))
    for i in range(n):
        fspace = d.get_space()
        fspace.select_hyperslab((i,), (1,))
        d.read(mspace, fspace, one.view("u%d" % size).reshape(1), mtype=mtype)
        out[i] = one[0]
    return out


def attribute(d, mtype):
    """The attribute "a" of `d` read into `mtype`, as raw bytes."""
    a = h5a.open(d, b"a")
    out = np.zeros((N, mtype.get_size()), "u1")
    a.read(out.view("u%d" % mtype.get_size()).reshape(N), mtype=mtype)
    return out


def build():
    with h5py.File(NAME, "w", libver="latest") as f:
        for name in TYPES:
            d = h5d.create(f.id, ("src_" + name).encode(), htype(name), h5s.create_simple((N,)))
            d.write(h5s.ALL, h5s.ALL, values(name))
            a = h5a.create(d, b"a", htype(name), h5s.create_simple((N,)))
            a.write(values(name))
        for s, v in PAIRS:
            dcpl = h5p.create(h5p.DATASET_CREATE)
            dcpl.set_virtual(h5s.create_simple((N,)), b".", ("src_" + s).encode(),
                             h5s.create_simple((N,)))
            h5d.create(f.id, ("%s_as_%s" % (s, v)).encode(), htype(v),
                       h5s.create_simple((N,)), dcpl=dcpl)
        f.flush()
        for s, v in PAIRS:
            d = h5d.open(f.id, ("%s_as_%s" % (s, v)).encode())
            raw = elementwise(d, htype(v), N)
            f.create_dataset("ref_%s_as_%s" % (s, v), data=raw.view(TYPES[v]).reshape(N))
        for s, m in TYPED:
            d = h5d.open(f.id, ("src_" + s).encode())
            raw = elementwise(d, NATIVE[m][0], N)
            f.create_dataset("typed_%s_%s" % (s, m), data=raw.view(NATIVE[m][1]).reshape(N))


def check(path):
    with h5py.File(path, "r") as f:
        for s, v in PAIRS:
            d = h5d.open(f.id, ("%s_as_%s" % (s, v)).encode())
            got = elementwise(d, htype(v), N)
            want = f["ref_%s_as_%s" % (s, v)][...]
            assert got.tobytes() == want.tobytes(), (h5py.version.hdf5_version, s, v)
        for s, m in TYPED:
            d = h5d.open(f.id, ("src_" + s).encode())
            want = f["typed_%s_%s" % (s, m)][...].tobytes()
            got = elementwise(d, NATIVE[m][0], N).tobytes()
            assert got == want, (h5py.version.hdf5_version, s, m)
            assert attribute(d, NATIVE[m][0]).tobytes() == want, (h5py.version.hdf5_version, s, m)


if sys.argv[1:2] != ["check"]:
    build()
check(NAME)

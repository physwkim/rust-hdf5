#!/usr/bin/env python3
"""Generate the fixture of `tests/float_normalization.rs`: numeric types with
each float normalization (H5Tset_norm) and with padding set to one
(H5Tset_pad, H5Tset_inpad), their values converted by libhdf5.

  float_normalization.h5 (libver latest):
    For each type T below, a dataset T and a root attribute T holding VALUES
    (floats, from native float or double as wide as T), INTS (integers, from
    native long long) or BITS (bit fields, from a native 16-bit bit field),
    converted by libhdf5 one element per H5Dwrite; "T_raw" holding the bit
    patterns RAW[T] stored as they are; "T_f64" and "T_raw_f64" (floats),
    "T_i64" and "T_raw_i64" (integers) or "T_b16" and "T_raw_b16" (bit
    fields) holding what this libhdf5 reads T and T_raw as in native double,
    long long or 16-bit bit field.

    none4, none8   IEEE binary32 / binary64 fields, H5T_NORM_NONE.
    msbset4        binary32 fields, H5T_NORM_MSBSET; a read of it fails, so
                   it has no "_f64". "msbset4_raw" and "msbset4_special"
                   hold only zeros, infinities, a NaN and subnormals, which
                   do read.
    padded4        4 bytes, offset 4, precision 24, sign 27, exponent 19+8,
                   mantissa 4+15, bias 127, every pad one, implied.
    padded_none4   padded4 with H5T_NORM_NONE.
    int_pad        a signed 32-bit integer of precision 20 at offset 6,
                   both pads one.
    bits_pad       a 16-bit bit field of precision 10 at offset 3, both
                   pads one.

Each element is converted alone because libhdf5 1.14.6 does not reset
H5T__conv_f_f's `denormalized` flag between the elements of one conversion
(H5Tconv_float.c:70 at hdf5_1.14.6): a value narrowed after a subnormal in
the same call rounds as a subnormal does. 2.0 resets it for each element
(H5Tconv_float.c:208 at eeba6ab8), so the two agree on a lone element.

With paths after "check", each named file's datasets, and its root
attributes named as types, must have the type and hold the stored bytes the
fixture's do.

Regenerate:  python3 gen_float_normalization.py  (from this dir); check
another libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import sys

import h5py
import numpy as np
from h5py import h5a, h5d, h5s, h5t

NAME = "float_normalization.h5"
VALUES = [1.0, -2.5, 0.15625, 3.0e30, 0.0, -0.0, np.inf, -np.inf, np.nan,
          1.0e-40, 3.4028235e38, 1.0e-45, -1.0 / 3, 6.0e-39, 1.0e300, 1.0e-300]
SPECIAL = [0.0, -0.0, np.inf, -np.inf, np.nan, 1.0e-40]
INTS = [0, 1, -1, 7, -7, 524287, -524288, 1000000, -1000000, 1023, 1024]
BITS = [0, 1, 7, 1023, 1024, 0xFFFF, 0x5555]
# Unnormalized and special patterns of a stored leading bit, and the
# ordinary ones around them.
RAW = {
    "none4": [0x3F800000, 0x3FC00000, 0x3FA00000, 0x7F800000, 0x7FC00000,
              0x7FC00001, 0xFFC00000, 0x00400000, 0x00000001, 0x80000000,
              0x00000000, 0x01000000, 0x7F400000],
    "none8": [0x3FF0000000000000, 0x3FF8000000000000, 0x7FF0000000000000,
              0x7FF8000000000000, 0x7FF8000000000001, 0x0008000000000000,
              0x0000000000000001, 0x8000000000000000, 0x0010000000000000],
    "msbset4": [0x00000000, 0x80000000, 0x7F800000, 0x00400000],
    "padded4": [0x0FFFFFF0, 0x5555555A, 0xA0000005, 0x07F80000, 0xFFFFFFFF],
    "padded_none4": [0x0FFFFFF0, 0x5555555A, 0xA0000005, 0x07F80000,
                     0x07FC0000, 0x00040000, 0x03F80000],
    "int_pad": [0x0000003F, 0xFFFFFFFF, 0x02000000, 0x01FFFFC0],
    "bits_pad": [0xFFFF, 0x1FF8, 0x0007, 0x2000],
}


def float_type(base, norm, fields=None, offset=None, prec=None, pads=False):
    t = base.copy()
    size = t.get_size()
    # libhdf5 checks the fields against the precision, so they go first,
    # and H5Tset_offset widens the type past its precision, so the size goes
    # back after.
    if offset is not None:
        t.set_offset(offset)
    if fields:
        t.set_fields(*fields)
    if prec is not None:
        t.set_precision(prec)
    t.set_size(size)
    if pads:
        t.set_pad(h5t.PAD_ONE, h5t.PAD_ONE)
        t.set_inpad(h5t.PAD_ONE)
    t.set_norm(norm)
    return t


def int_type(base, prec, offset):
    t = base.copy()
    t.set_precision(prec)
    t.set_offset(offset)
    t.set_pad(h5t.PAD_ONE, h5t.PAD_ONE)
    return t


# h5py sets no precision, offset or padding on a bit field, so this one is
# H5Tdecode'd: class 4, both pads one, 2 bytes, offset 3, precision 10.
PRE = h5t.STD_I32LE.encode()[:2]
BITS_PAD = h5t.decode(PRE + bytes([0x14, 0x06, 0, 0, 2, 0, 0, 0, 3, 0, 10, 0]))

PADDED = dict(fields=(27, 19, 8, 4, 15), prec=24, offset=4, pads=True)
TYPES = {
    "none4": float_type(h5t.IEEE_F32LE, h5t.NORM_NONE),
    "none8": float_type(h5t.IEEE_F64LE, h5t.NORM_NONE),
    "msbset4": float_type(h5t.IEEE_F32LE, h5t.NORM_MSBSET),
    "padded4": float_type(h5t.IEEE_F32LE, h5t.NORM_IMPLIED, **PADDED),
    "padded_none4": float_type(h5t.IEEE_F32LE, h5t.NORM_NONE, **PADDED),
    "int_pad": int_type(h5t.STD_I32LE, 20, 6),
    "bits_pad": BITS_PAD,
}
FLOATS = ["none4", "none8", "msbset4", "padded4", "padded_none4"]


def written(name):
    """The memory type, numpy type and values a dataset of `name` is
    written from."""
    if name in FLOATS:
        if TYPES[name].get_size() == 4:
            return h5t.NATIVE_FLOAT, np.float32, VALUES
        return h5t.NATIVE_DOUBLE, np.float64, VALUES
    if name == "bits_pad":
        # libhdf5 converts a bit field only to and from another one.
        return h5t.NATIVE_B16, np.uint16, BITS
    return h5t.NATIVE_INT64, np.int64, INTS


def read_as(name):
    """The memory type and numpy type a dataset of `name` is read as, and
    the suffix of the dataset holding what it reads."""
    if name in FLOATS:
        return h5t.NATIVE_DOUBLE, np.float64, "_f64"
    if name == "bits_pad":
        return h5t.NATIVE_B16, np.uint16, "_b16"
    return h5t.NATIVE_INT64, np.int64, "_i64"


def stored(obj):
    """The stored bytes of dataset or attribute `obj`, unconverted."""
    t = obj.get_type()
    out = np.zeros(obj.get_space().get_simple_extent_npoints() * t.get_size(), dtype="u1")
    if isinstance(obj, h5a.AttrID):
        obj.read(out, mtype=t)
    else:
        obj.read(h5s.ALL, h5s.ALL, out, mtype=t)
    return out.tobytes()


def read_native(dset, name):
    mtype, dt, _ = read_as(name)
    out = np.zeros(dset.get_space().get_simple_extent_npoints(), dtype=dt)
    dset.read(h5s.ALL, h5s.ALL, out, mtype=mtype)
    return out


def raw_bytes(name):
    t = TYPES[name]
    return b"".join(v.to_bytes(t.get_size(), "little") for v in RAW[name])


def convert_alone(fid, path, name, vals):
    """A dataset of `name`'s type holding `vals`, each element converted by
    its own H5Dwrite."""
    mtype, dt, _ = written(name)
    space = h5s.create_simple((len(vals),))
    d = h5d.create(fid, path, TYPES[name], space)
    one = h5s.create_simple((1,))
    # 1e300 is an infinity as a float, as the value it is written as.
    with np.errstate(over="ignore"):
        data = np.array(vals, dtype=dt)
    for i in range(len(vals)):
        space.select_hyperslab((i,), (1,))
        d.write(one, space, data[i:i + 1], mtype=mtype)
    return d


def build():
    with h5py.File(NAME, "w", libver="latest") as f:
        for name, t in TYPES.items():
            vals = written(name)[2]
            d = convert_alone(f.id, name.encode(), name, vals)
            a = h5a.create(f.id, name.encode(), t, h5s.create_simple((len(vals),)))
            a.write(np.frombuffer(stored(d), dtype="u1"), mtype=t)
            r = h5d.create(f.id, (name + "_raw").encode(), t,
                           h5s.create_simple((len(RAW[name]),)))
            r.write(h5s.ALL, h5s.ALL, np.frombuffer(raw_bytes(name), dtype="u1"), mtype=t)
            suffix = read_as(name)[2]
            if name != "msbset4":
                f.create_dataset(name + suffix, data=read_native(d, name))
            f.create_dataset(name + "_raw" + suffix, data=read_native(r, name))
        s = convert_alone(f.id, b"msbset4_special", "msbset4", SPECIAL)
        f.create_dataset("msbset4_special_f64", data=read_native(s, "msbset4"))


def same(a, b):
    return np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


def check():
    version = h5py.version.hdf5_version
    with h5py.File(NAME, "r") as f, h5py.File("float_normalization_mem.h5", "w", driver="core",
                                               backing_store=False) as m:
        for name, t in TYPES.items():
            d = h5d.open(f.id, name.encode())
            assert d.get_type().encode() == t.encode(), (version, name)
            assert stored(h5a.open(f.id, name.encode())) == stored(d), (version, name)
            c = convert_alone(m.id, name.encode(), name, written(name)[2])
            assert stored(c) == stored(d), (version, name)
            suffix = read_as(name)[2]
            if name == "msbset4":
                try:
                    read_native(d, name)
                except Exception:
                    pass
                else:
                    raise AssertionError((version, "msbset4 read"))
            else:
                assert same(read_native(d, name), f[name + suffix][...]), (version, name)
            r = h5d.open(f.id, (name + "_raw").encode())
            assert stored(r) == raw_bytes(name), (version, name)
            assert same(read_native(r, name), f[name + "_raw" + suffix][...]), (version, name)
        s = h5d.open(f.id, b"msbset4_special")
        assert same(read_native(s, "msbset4"), f["msbset4_special_f64"][...]), version


def check_same(path):
    with h5py.File(NAME, "r") as f, h5py.File(path, "r") as m:
        pairs = [(n, h5d.open(f.id, n.encode()), h5d.open(m.id, n.encode())) for n in m]
        pairs += [("attribute " + n, h5a.open(f.id, n.encode()), h5a.open(m.id, n.encode()))
                  for n in TYPES if n in m.attrs]
        for name, a, b in pairs:
            assert a.get_type().encode() == b.get_type().encode(), (path, name)
            assert stored(a) == stored(b), (path, name)


if sys.argv[1:2] != ["check"]:
    build()
check()
for made in sys.argv[2:]:
    check_same(made)

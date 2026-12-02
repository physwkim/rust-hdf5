#!/usr/bin/env python3
"""Generate the fixture of `tests/f16_int.rs`: native integers converted to
native binary16 and back by libhdf5's hard conversions (H5T__conv_int__Float16
and the rest, H5Tconv_integer.c and H5Tconv_float.c at eeba6ab8), through a
virtual dataset and through H5Dwrite.

  f16_int.h5 (made by libhdf5):
    src_<I>          native integer I holding values libhdf5 converts to f16
    <I>_as_f16       virtual, f16, mapping all of src_<I>
    ref_<I>_as_f16   f16: what libhdf5 reads from <I>_as_f16
    w_<I>_as_f16     f16: src_<I>'s values written with memory type I
    src_f16_<I>      f16 holding the values whose conversion to I C defines
    f16_as_<I>       virtual, type I, mapping all of src_f16_<I>
    ref_f16_as_<I>   type I: what libhdf5 reads from f16_as_<I>
    w_f16_as_<I>     type I: src_f16_<I>'s values written with memory type f16
    edge_f16_<I>     f16 holding values whose conversion to I is undefined in
                     C (NaN, an infinity or a negative into an unsigned type
                     when cast unchecked, 32768 into a short); no reference
    edge_f16_as_<I>  virtual, type I, mapping all of edge_f16_<I>

Both libhdf5 1.14.6 and 2.0 as h5py ships them are built with _Float16 and
take these hard paths (H5Tcompiler_conv says so).

Regenerate:  python3 gen_f16_int.py  (from this dir); check another libhdf5
against the file with an argument "check".
Requires h5py (libhdf5).
"""
import ctypes
import re
import sys

import h5py
import numpy as np
from h5py import _conv, h5d, h5p, h5s, h5t

_conv.unregister_converters()
NAME = "f16_int.h5"


def libhdf5():
    """The libhdf5 h5py runs on."""
    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps
                    if re.search(r"/libhdf5(-[0-9a-f]+)?\.so", line))
    lib = ctypes.CDLL(path)
    for fn in (lib.H5Dread, lib.H5Dwrite):
        fn.argtypes = [ctypes.c_int64] * 5 + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
    lib.H5Tcompiler_conv.argtypes = [ctypes.c_int64, ctypes.c_int64]
    return lib


H5 = libhdf5()
F16 = h5t.IEEE_F16LE
INTS = {
    "i8": (h5t.NATIVE_INT8, "<i1"), "u8": (h5t.NATIVE_UINT8, "<u1"),
    "i16": (h5t.NATIVE_INT16, "<i2"), "u16": (h5t.NATIVE_UINT16, "<u2"),
    "i32": (h5t.NATIVE_INT32, "<i4"), "u32": (h5t.NATIVE_UINT32, "<u4"),
    "i64": (h5t.NATIVE_INT64, "<i8"), "u64": (h5t.NATIVE_UINT64, "<u8"),
}
TO_F16 = {
    "i8": [-128, -1, 0, 1, 127],
    "u8": [0, 1, 200, 255],
    "i16": [-32768, -2049, 2049, 2051, 4097, 32767, 0],
    "u16": [0, 2049, 65504, 65505, 65519, 65520, 65535],
    "i32": [2049, 2050, 2051, 4099, 65504, 65505, -65504, -65505, 100000, -100000,
            2147483647, -2147483648],
    "u32": [0, 65504, 65505, 4294967295],
    "i64": [65519, -65519, 9223372036854775807, -9223372036854775808, 3],
    "u64": [65504, 65505, 18446744073709551615, 7],
}
FROM_F16 = [0.0, -0.0, 1.5, -1.5, 2.5, -2.5, 0.99951171875, 6.103515625e-05,
            5.960464477539063e-08, 127.0, 127.5, 128.0, -128.0, -128.5, -129.0, 255.0,
            255.5, 256.0, 1000.5, 2048.0, -32768.0, 65504.0, -65504.0, -0.5, -1.0,
            np.inf, -np.inf, np.nan]
UNSIGNED = {"u8", "u16", "u32", "u64"}
CHECKED = {"i8", "u8", "i16"}  # H5T_CONV_Fx; the others are H5T_CONV_fX


def undefined(i, v):
    """Whether C leaves converting the f16 `v` to `i` undefined on its path."""
    if np.isnan(v):
        return True
    if i in CHECKED:
        return i == "i16" and v == 32768.0
    return np.isinf(v) or (i in UNSIGNED and v <= -1.0)


def f16_values(i, edge):
    vs = [v for v in FROM_F16 + [32768.0] if undefined(i, v) == edge]
    return np.array(vs, "<f2")


def read(ds, mtype, n):
    out = np.zeros(n * mtype.get_size(), np.uint8)
    assert H5.H5Dread(ds.id, mtype.id, 0, 0, 0, out.ctypes.data) >= 0
    return out


def write(ds, mtype, buf):
    if H5.H5Dwrite(ds.id, mtype.id, 0, 0, 0, buf.ctypes.data) < 0:
        raise RuntimeError("H5Dwrite failed")


def stored(f, name, dtype, mtype, buf):
    n = buf.nbytes // mtype.get_size()
    ds = h5d.create(f.id, name.encode(), dtype, h5s.create_simple((n,)))
    write(ds, mtype, buf)
    return ds


def virtual(f, name, dtype, src, n):
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_virtual(h5s.create_simple((n,)), b".", src.encode(), h5s.create_simple((n,)))
    h5d.create(f.id, name.encode(), dtype, h5s.create_simple((n,)), dcpl=dcpl)


def cases():
    """(source name, source type, its values, destination name, its type)."""
    for i, (t, np_type) in INTS.items():
        yield "src_" + i, t, np.array(TO_F16[i], np_type), i + "_as_f16", F16
        yield "src_f16_" + i, F16, f16_values(i, False), "f16_as_" + i, t


def scratch():
    return h5py.File("scratch", "w", driver="core", backing_store=False, libver="latest")


def build():
    for t, _ in INTS.values():
        assert H5.H5Tcompiler_conv(t.id, F16.id) > 0 and H5.H5Tcompiler_conv(F16.id, t.id) > 0
    with h5py.File(NAME, "w", libver="latest") as f:
        for src, st, vals, dst, dt in cases():
            stored(f, src, st, st, vals)
            virtual(f, dst, dt, src, len(vals))
        for i, (t, _) in INTS.items():
            edge = f16_values(i, True)
            stored(f, "edge_f16_" + i, F16, F16, edge)
            virtual(f, "edge_f16_as_" + i, t, "edge_f16_" + i, len(edge))
        f.flush()
        for src, st, vals, dst, dt in cases():
            got = read(h5d.open(f.id, dst.encode()), dt, len(vals))
            stored(f, "ref_" + dst, dt, dt, got)
            stored(f, "w_" + dst, dt, st, vals)


def check():
    with h5py.File(NAME, "r") as f, scratch() as g:
        for src, st, vals, dst, dt in cases():
            n = len(vals)
            want = read(h5d.open(f.id, ("ref_" + dst).encode()), dt, n)
            assert (read(h5d.open(f.id, dst.encode()), dt, n) == want).all(), (
                h5py.version.hdf5_version, dst)
            want = read(h5d.open(f.id, ("w_" + dst).encode()), dt, n)
            got = read(stored(g, dst, dt, st, vals), dt, n)
            assert (got == want).all(), (h5py.version.hdf5_version, "w_" + dst, got, want)


if sys.argv[1:2] != ["check"]:
    build()
check()

#!/usr/bin/env python3
"""Generate the fixture of `tests/attr_handle_max_dims.rs`: attributes whose
dataspace has maximum dimensions past its current ones, which a write
through a handle keeps, as H5Awrite does (H5O__attr_write copies the value
in and changes nothing else, H5Oattribute.c:805-806 at eeba6ab8).

  attr_handle_max_dims.h5 (made by libhdf5), the dataset "x" (int32[2])
  with the attributes, each of shape (2,) and zero or empty:
    "vs"  vlen UTF-8 strings, maximum (5,)
    "fs"  fixed 4-byte ASCII strings, null-padded, maximum unlimited
    "rf"  object references, maximum (4,)
    "n"   int32, maximum (6,)

With "write PATH", libhdf5 writes into PATH's attributes what the test
writes through the crate's handles: ["a", "b"] into "vs" and ["cd",
"efghij"] into "fs", as C strings of the attribute's character set, a
fixed-length one each as wide as the longest and null-terminated;
references to "/" and "/x" into "rf"; and int32 [1, 2] into "n". H5Awrite
is called through ctypes with h5py's converters unregistered, so that every
result is libhdf5's.

With "describe PATH", prints each attribute of "x": its name, shape,
maximum shape, datatype and value, a fixed-size one as its stored bytes and
a reference as the path of what it names.

Regenerate:  python3 gen_attr_handle_max_dims.py  (from this dir)
Requires h5py (libhdf5).
"""
import ctypes
import re
import sys

import h5py
import numpy as np
from h5py import _conv, h5a, h5s, h5t

NAME = "attr_handle_max_dims.h5"


def libhdf5():
    """The libhdf5 h5py runs on."""
    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps
                    if re.search(r"/libhdf5(-[0-9a-f]+)?\.so", line))
    lib = ctypes.CDLL(path)
    for fn in (lib.H5Awrite, lib.H5Aread):
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        fn.restype = ctypes.c_int
    lib.H5Rcreate.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_char_p,
                              ctypes.c_int, ctypes.c_int64]
    return lib


H5 = libhdf5()


def string_type(size, cset, pad=h5t.STR_NULLTERM):
    t = h5t.C_S1.copy()
    t.set_size(size)
    t.set_cset(cset)
    if size != h5t.VARIABLE:
        t.set_strpad(pad)
    return t


def make():
    with h5py.File(NAME, "w") as f:
        x = f.create_dataset("x", data=np.arange(2, dtype="<i4"))
        for name, ftype, most in [
            ("vs", string_type(h5t.VARIABLE, h5t.CSET_UTF8), 5),
            ("fs", string_type(4, h5t.CSET_ASCII, h5t.STR_NULLPAD), h5s.UNLIMITED),
            ("rf", h5t.STD_REF_OBJ, 4),
            ("n", h5t.STD_I32LE, 6),
        ]:
            h5a.create(x.id, name.encode(), ftype, h5s.create_simple((2,), (most,)))


def awrite(x, name, mtype, buf):
    attr = h5a.open(x, name.encode())
    assert H5.H5Awrite(attr.id, mtype.id, ctypes.cast(buf, ctypes.c_void_p)) >= 0


def strings(attr_type, *values):
    """values as C strings of attr_type's character set: an array of
    pointers for a vlen string, else of strings as wide as the longest and
    null-terminated. The memory type and the buffer."""
    raw = [v.encode() for v in values]
    cset = attr_type.get_cset()
    if attr_type.is_variable_str():
        return string_type(h5t.VARIABLE, cset), (ctypes.c_char_p * len(raw))(*raw)
    width = max(len(r) for r in raw) + 1
    buf = ctypes.create_string_buffer(b"".join(r.ljust(width, b"\0") for r in raw),
                                      width * len(raw))
    return string_type(width, cset), buf


def write(path):
    _conv.unregister_converters()
    with h5py.File(path, "r+") as f:
        x = f["x"].id
        for name, values in [("vs", ["a", "b"]), ("fs", ["cd", "efghij"])]:
            awrite(x, name, *strings(h5a.open(x, name.encode()).get_type(), *values))
        refs = (ctypes.c_uint64 * 2)()
        for i, target in enumerate([b"/", b"/x"]):
            assert H5.H5Rcreate(ctypes.byref(refs, 8 * i), f.id.id, target, 0, -1) >= 0
        awrite(x, "rf", h5t.STD_REF_OBJ, refs)
        awrite(x, "n", h5t.NATIVE_INT32, (ctypes.c_int32 * 2)(1, 2))


def describe(path):
    with h5py.File(path, "r") as f:
        x = f["x"]
        for name in sorted(x.attrs):
            a = h5a.open(x.id, name.encode())
            space = a.get_space()
            t = a.get_type()
            cls = t.get_class()
            info = [name, str(space.get_simple_extent_dims()),
                    str(space.get_simple_extent_dims(True)), str(cls), str(t.get_size())]
            if cls == h5t.STRING:
                info += [str(t.get_cset()),
                         "var" if t.is_variable_str() else str(t.get_strpad())]
            if cls == h5t.STRING and t.is_variable_str():
                info.append(repr(np.asarray(x.attrs[name]).tolist()))
            elif cls == h5t.REFERENCE:
                info += [f[r].name for r in x.attrs[name]]
            else:
                buf = ctypes.create_string_buffer(
                    t.get_size() * int(np.prod(a.shape, dtype=np.int64)))
                assert H5.H5Aread(a.id, t.id, ctypes.cast(buf, ctypes.c_void_p)) >= 0
                info.append(buf.raw.hex())
            print(*info)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        make()
    elif sys.argv[1] == "write":
        write(sys.argv[2])
    elif sys.argv[1] == "describe":
        describe(sys.argv[2])

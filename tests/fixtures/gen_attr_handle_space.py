#!/usr/bin/env python3
"""Generate the fixture of `tests/attr_handle_space.rs`: attributes whose
dataspace a write through a handle writes into, as H5Awrite does
(H5A__write, H5Aint.c:853-858 at eeba6ab8: one value per element of the
attribute's dataspace, and with none nothing is written).

  attr_handle_space.h5 (made by libhdf5), the dataset "x" (int32[2]) with
  the attributes:
    "null"   int32, the NULL dataspace (h5py's Empty)
    "none"   int32, shape (0,)
    "three"  int32 [1, 2, 3]

With "write PATH", libhdf5 does to PATH what the test does through the
crate's handles: H5Awrite "null" from int32[3] and from a vlen UTF-8 string,
"none" from no values, and H5Acreate + H5Awrite "one" (vlen UTF-8, shape
(1,)) = ["x"] and "grid" (int32, shape (2, 3)) = 0..6. The writes the crate
refuses, a count other than the dataspace's, write nothing. H5Awrite is
called through ctypes with h5py's converters unregistered, past h5py's own
check for a conversion path, so that every result is libhdf5's.

With "describe PATH", prints each attribute of "x": its name, dataspace
class and shape, datatype and value.

Regenerate:  python3 gen_attr_handle_space.py  (from this dir)
Requires h5py (libhdf5).
"""
import ctypes
import re
import sys

import h5py
import numpy as np
from h5py import _conv, h5a, h5s, h5t

NAME = "attr_handle_space.h5"


def libhdf5():
    """The libhdf5 h5py runs on."""
    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps
                    if re.search(r"/libhdf5(-[0-9a-f]+)?\.so", line))
    lib = ctypes.CDLL(path)
    lib.H5Awrite.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.H5Awrite.restype = ctypes.c_int
    return lib


H5 = libhdf5()


def awrite(attr, mtype, buf):
    """H5Awrite, which must succeed."""
    assert H5.H5Awrite(attr.id, mtype.id, ctypes.cast(buf, ctypes.c_void_p)) >= 0


def strings(*values):
    """A buffer of C strings, as a vlen string memory type takes them."""
    return (ctypes.c_char_p * len(values))(*(v.encode() for v in values))


def ints(*values):
    return (ctypes.c_int32 * max(len(values), 1))(*values)


def vlen_utf8():
    t = h5t.C_S1.copy()
    t.set_size(h5t.VARIABLE)
    t.set_cset(h5t.CSET_UTF8)
    return t


def make():
    with h5py.File(NAME, "w") as f:
        x = f.create_dataset("x", data=np.arange(2, dtype="<i4"))
        x.attrs["null"] = h5py.Empty("<i4")
        x.attrs.create("none", np.zeros(0, "<i4"))
        x.attrs["three"] = np.array([1, 2, 3], "<i4")


def write(path):
    _conv.unregister_converters()
    i4 = h5t.NATIVE_INT32
    with h5py.File(path, "r+") as f:
        x = f["x"].id
        awrite(h5a.open(x, b"null"), i4, ints(1, 2, 3))
        awrite(h5a.open(x, b"null"), vlen_utf8(), strings("x"))
        awrite(h5a.open(x, b"none"), i4, ints())
        one = h5a.create(x, b"one", vlen_utf8(), h5s.create_simple((1,)))
        awrite(one, vlen_utf8(), strings("x"))
        grid = h5a.create(x, b"grid", h5t.STD_I32LE, h5s.create_simple((2, 3)))
        awrite(grid, i4, ints(*range(6)))


def describe(path):
    with h5py.File(path, "r") as f:
        x = f["x"]
        for name in sorted(x.attrs):
            a = h5a.open(x.id, name.encode())
            space = a.get_space()
            kind = {h5s.NULL: "null", h5s.SCALAR: "scalar",
                    h5s.SIMPLE: "simple"}[space.get_simple_extent_type()]
            t = a.get_type()
            value = x.attrs[name]
            value = "Empty" if isinstance(value, h5py.Empty) else repr(
                np.asarray(value).tolist())
            print(name, kind, space.shape, t.get_class(), t.get_size(),
                  t.get_cset() if t.get_class() == h5t.STRING else "-", value)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        make()
    elif sys.argv[1] == "write":
        write(sys.argv[2])
    elif sys.argv[1] == "describe":
        describe(sys.argv[2])

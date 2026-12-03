#!/usr/bin/env python3
"""Generate the fixture of `tests/attr_handle_read.rs`: attributes a handle
writes and then reads, as H5Aread gives the value H5Awrite left in the
handle (H5A__write keeps the converted value in attr->shared->data,
H5Aint.c:912-913 and 926 at eeba6ab8; H5A__read reads it from there,
H5Aint.c:769 and 799).

  attr_handle_read.h5 (made by libhdf5), the dataset "x" (int32[2]) with
  the attributes:
    "n"      int32 1
    "v"      a vlen UTF-8 string "old"
    "f5"     a fixed 5-byte ASCII string, null-padded, "old"
    "names"  vlen ASCII strings, shape (2,), ["a", "b"]
    "ref"    an object reference, to "x"
  on the root group "r", a big-endian int16 3; and on the committed int32
  "ct", "tn" int32 1 and "tv" a vlen UTF-8 string "old".

With "probe PATH", libhdf5 does to PATH what the test does through the
crate's handles, reading each attribute back through the handle that wrote
it, and prints each read as "NAME VALUE,VALUE...":
  opened handles: f64 7.9 into "n"; "new" into "v"; "hello world" into
  "f5"; ["cd", "e"] into "names"; a reference to "/" into "ref"; i64 70000
  into the root's "r"; f64 7.9 and "new" into "ct"'s "tn" and "tv";
  created handles (H5Acreate, then H5Awrite twice): "c" int32 [3] from
  int32 [1, 2, 3] and then f64 [1.5, 2.5, -1.7]; "s" a scalar vlen UTF-8
  string from "x" and then "yz"; "bref" a scalar object reference to "/x".
Strings are written as C strings of the attribute's character set. H5Awrite
and H5Aread are called through ctypes with h5py's converters unregistered,
so that every result is libhdf5's.

Regenerate:  python3 gen_attr_handle_read.py  (from this dir)
Requires h5py (libhdf5).
"""
import ctypes
import re
import sys

import h5py
import numpy as np
from h5py import _conv, h5a, h5s, h5t

NAME = "attr_handle_read.h5"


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
    lib.H5Rget_name.argtypes = [ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
                                ctypes.c_char_p, ctypes.c_size_t]
    lib.H5Rget_name.restype = ctypes.c_ssize_t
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
        x.attrs.create("n", 1, dtype="<i4")
        x.attrs.create("v", "old", dtype=h5py.string_dtype("utf-8"))
        x.attrs.create("f5", b"old", dtype=h5py.string_dtype("ascii", 5))
        x.attrs.create("names", ["a", "b"], dtype=h5py.string_dtype("ascii"))
        x.attrs["ref"] = x.ref
        f.attrs.create("r", 3, dtype=">i2")
        f["ct"] = np.dtype("<i4")
        f["ct"].attrs.create("tn", 1, dtype="<i4")
        f["ct"].attrs.create("tv", "old", dtype=h5py.string_dtype("utf-8"))


def awrite(attr, mtype, buf):
    assert H5.H5Awrite(attr.id, mtype.id, ctypes.cast(buf, ctypes.c_void_p)) >= 0


def numbers(ctype, *values):
    return (ctype * len(values))(*values)


def strings(attr, *values):
    """values as C strings of attr's character set: an array of pointers
    for a vlen string, else of strings as wide as the longest and
    null-terminated. The memory type and the buffer."""
    raw = [v.encode() for v in values]
    ftype = attr.get_type()
    cset = ftype.get_cset()
    if ftype.is_variable_str():
        return string_type(h5t.VARIABLE, cset), (ctypes.c_char_p * len(raw))(*raw)
    width = max(len(r) for r in raw) + 1
    buf = ctypes.create_string_buffer(b"".join(r.ljust(width, b"\0") for r in raw),
                                      width * len(raw))
    return string_type(width, cset), buf


def count(attr):
    return int(np.prod(attr.shape, dtype=np.int64))


def read(f, attr):
    """attr's value as H5Aread gives it through attr."""
    ftype = attr.get_type()
    cls = ftype.get_class()
    n = count(attr)
    if cls == h5t.INTEGER:
        buf = (ctypes.c_int64 * n)()
        assert H5.H5Aread(attr.id, h5t.NATIVE_INT64.id, ctypes.cast(buf, ctypes.c_void_p)) >= 0
        return [str(v) for v in buf]
    if cls == h5t.STRING and ftype.is_variable_str():
        buf = (ctypes.c_char_p * n)()
        mtype = string_type(h5t.VARIABLE, ftype.get_cset())
        assert H5.H5Aread(attr.id, mtype.id, ctypes.cast(buf, ctypes.c_void_p)) >= 0
        return [v.decode() for v in buf]
    if cls == h5t.STRING:
        size = ftype.get_size()
        buf = ctypes.create_string_buffer(size * n)
        assert H5.H5Aread(attr.id, ftype.id, ctypes.cast(buf, ctypes.c_void_p)) >= 0
        return [buf.raw[i * size:(i + 1) * size].split(b"\0")[0].decode() for i in range(n)]
    assert cls == h5t.REFERENCE
    buf = (ctypes.c_uint64 * n)()
    assert H5.H5Aread(attr.id, h5t.STD_REF_OBJ.id, ctypes.cast(buf, ctypes.c_void_p)) >= 0
    names = []
    for i in range(n):
        name = ctypes.create_string_buffer(256)
        assert H5.H5Rget_name(f.id.id, 0, ctypes.byref(buf, 8 * i), name, 256) > 0
        names.append(name.value.decode())
    return names


def show(f, name, attr):
    print(name, ",".join(read(f, attr)))


def reference(f, path):
    ref = (ctypes.c_uint64 * 1)()
    assert H5.H5Rcreate(ctypes.cast(ref, ctypes.c_void_p), f.id.id, path, 0, -1) >= 0
    return ref


def probe(path):
    _conv.unregister_converters()
    with h5py.File(path, "r+") as f:
        x = f["x"].id
        f8, i4, i8 = h5t.NATIVE_DOUBLE, h5t.NATIVE_INT32, h5t.NATIVE_INT64

        n = h5a.open(x, b"n")
        awrite(n, f8, numbers(ctypes.c_double, 7.9))
        show(f, "n", n)
        for name, values in [("v", ["new"]), ("f5", ["hello world"]), ("names", ["cd", "e"])]:
            attr = h5a.open(x, name.encode())
            awrite(attr, *strings(attr, *values))
            show(f, name, attr)
        ref = h5a.open(x, b"ref")
        awrite(ref, h5t.STD_REF_OBJ, reference(f, b"/"))
        show(f, "ref", ref)
        r = h5a.open(f.id, b"r")
        awrite(r, i8, numbers(ctypes.c_int64, 70000))
        show(f, "r", r)
        ct = f["ct"].id
        tn = h5a.open(ct, b"tn")
        awrite(tn, f8, numbers(ctypes.c_double, 7.9))
        show(f, "tn", tn)
        tv = h5a.open(ct, b"tv")
        awrite(tv, *strings(tv, "new"))
        show(f, "tv", tv)

        c = h5a.create(x, b"c", h5t.STD_I32LE, h5s.create_simple((3,)))
        awrite(c, i4, numbers(ctypes.c_int32, 1, 2, 3))
        show(f, "c", c)
        awrite(c, f8, numbers(ctypes.c_double, 1.5, 2.5, -1.7))
        show(f, "c", c)
        s = h5a.create(x, b"s", string_type(h5t.VARIABLE, h5t.CSET_UTF8), h5s.create(h5s.SCALAR))
        for value in ["x", "yz"]:
            awrite(s, *strings(s, value))
            show(f, "s", s)
        bref = h5a.create(x, b"bref", h5t.STD_REF_OBJ, h5s.create(h5s.SCALAR))
        awrite(bref, h5t.STD_REF_OBJ, reference(f, b"/x"))
        show(f, "bref", bref)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        make()
    elif sys.argv[1] == "probe":
        probe(sys.argv[2])

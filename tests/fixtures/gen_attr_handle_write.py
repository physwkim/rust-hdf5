#!/usr/bin/env python3
"""Generate the fixture of `tests/attr_handle_write.rs`: attributes a write
through a handle converts into, as H5Awrite does (H5A__write, H5Aint.c:
864-904 at eeba6ab8: H5T_path_find from the memory type to the attribute's,
then H5O__attr_write, which copies the value in and changes nothing else,
H5Oattribute.c:805-806).

  attr_handle_write.h5 (made by libhdf5), the dataset "x" (int32[2]) with
  the attributes, each zero or empty:
    "i4x3"      int32 [3]
    "u1", "u1n" uint8
    "f4"        float32
    "i2be"      big-endian int16
    "committed" the committed int32 "ct"
    "vascii", "vutf8"           vlen strings, ASCII and UTF-8
    "fixed5", "fixed5sp", "fixed5np"
                fixed 5-byte ASCII strings, null-terminated, space- and
                null-padded
    "fixedu4"   a fixed 4-byte UTF-8 string, null-terminated
    "names"     fixed 3-byte ASCII strings, null-padded, shape (2,)
    "vnames"    vlen ASCII strings, shape (2,)
    "ref"       an object reference, to "x"
  and the committed int32 "ct" itself with "ti" (big-endian int16) and
  "ts" (a vlen ASCII string).

With "write PATH", libhdf5 writes into PATH's attributes what the test
writes through the crate's handles, each from the memory type the crate's
value has: f64 [1.5, 2.5, -1.7] into "i4x3"; i32 300 and -5 into "u1" and
"u1n"; f64 0.1 into "f4"; i64 70000 into "i2be"; f64 5.9 into "committed";
and strings as C strings of the attribute's character set, a fixed-length
one each as wide as the longest and null-terminated: "hey" into "vascii",
"héllo" into "vutf8" and "fixedu4", "hello world" into "fixed5", "hi" into
"fixed5sp" and "fixed5np", ["ab", "cdef"] into "names" and ["x", "yz"]
into "vnames"; a reference to "/" into "ref"; and i64 70000 and "hey"
into "ct"'s "ti" and "ts". The writes libhdf5
refuses (strings into "i4x3", a string into "u1", which no integer converts
from) write nothing.

With "write-committed PATH", libhdf5 does to a copy of
unread_type_free.h5 what the test does: deletes "tx", then writes i32 5
into "x"'s attribute "a", whose type "tx" named.

With "write-vax PATH", libhdf5 writes into a copy of vax_float_v1.h5 or
vax_float_v2.h5 what the test does: [1.0, -2.5, 0.15625, 3.0e30, 0.0,
-0.0] into the H5T_VAX_F32 and H5T_VAX_F64 attributes "f4" and "f8" of
"host", from f32 and f64. libhdf5 2.0 reorders only half of each value it
converts to VAX (H5Tconv_float.c:615-631 at eeba6ab8), where 1.14.6
reorders all of it.

H5Awrite is called through ctypes with h5py's converters unregistered,
past h5py's own check for a conversion path, so that every result is
libhdf5's.

With "describe PATH [OBJECT...]", prints each attribute of each OBJECT
("x" when none is given): its name, shape, datatype (and for a committed one its
reference count) and value, a fixed-size one as its stored bytes and a
reference as the path of what it names.

Regenerate:  python3 gen_attr_handle_write.py  (from this dir)
Requires h5py (libhdf5).
"""
import ctypes
import re
import sys

import h5py
import numpy as np
from h5py import _conv, h5a, h5o, h5s, h5t

NAME = "attr_handle_write.h5"


def libhdf5():
    """The libhdf5 h5py runs on."""
    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps
                    if re.search(r"/libhdf5(-[0-9a-f]+)?\.so", line))
    lib = ctypes.CDLL(path)
    for fn in (lib.H5Awrite, lib.H5Aread):
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        fn.restype = ctypes.c_int
    lib.H5Eset_auto2.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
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
        f["ct"] = np.dtype("<i4")
        scalar = h5s.create(h5s.SCALAR)
        for name, ftype, shape in [
            ("i4x3", h5t.STD_I32LE, (3,)),
            ("u1", h5t.STD_U8LE, ()),
            ("u1n", h5t.STD_U8LE, ()),
            ("f4", h5t.IEEE_F32LE, ()),
            ("i2be", h5t.STD_I16BE, ()),
            ("committed", f["ct"].id, ()),
            ("vascii", string_type(h5t.VARIABLE, h5t.CSET_ASCII), ()),
            ("vutf8", string_type(h5t.VARIABLE, h5t.CSET_UTF8), ()),
            ("fixed5", string_type(5, h5t.CSET_ASCII), ()),
            ("fixed5sp", string_type(5, h5t.CSET_ASCII, h5t.STR_SPACEPAD), ()),
            ("fixed5np", string_type(5, h5t.CSET_ASCII, h5t.STR_NULLPAD), ()),
            ("fixedu4", string_type(4, h5t.CSET_UTF8), ()),
            ("names", string_type(3, h5t.CSET_ASCII, h5t.STR_NULLPAD), (2,)),
            ("vnames", string_type(h5t.VARIABLE, h5t.CSET_ASCII), (2,)),
        ]:
            space = h5s.create_simple(shape) if shape else scalar
            h5a.create(x.id, name.encode(), ftype, space)
        x.attrs["ref"] = x.ref
        h5a.create(f["ct"].id, b"ti", h5t.STD_I16BE, scalar)
        h5a.create(f["ct"].id, b"ts", string_type(h5t.VARIABLE, h5t.CSET_ASCII), scalar)


def awrite(x, name, mtype, buf):
    """H5Awrite into x's attribute `name`; whether libhdf5 took it."""
    attr = h5a.open(x, name.encode())
    return H5.H5Awrite(attr.id, mtype.id, ctypes.cast(buf, ctypes.c_void_p)) >= 0


def numbers(ctype, *values):
    return (ctype * len(values))(*values)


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
    H5.H5Eset_auto2(0, None, None)
    with h5py.File(path, "r+") as f:
        x = f["x"].id
        f8, i4, i8 = h5t.NATIVE_DOUBLE, h5t.NATIVE_INT32, h5t.NATIVE_INT64
        took = [
            awrite(x, "i4x3", f8, numbers(ctypes.c_double, 1.5, 2.5, -1.7)),
            awrite(x, "u1", i4, numbers(ctypes.c_int32, 300)),
            awrite(x, "u1n", i4, numbers(ctypes.c_int32, -5)),
            awrite(x, "f4", f8, numbers(ctypes.c_double, 0.1)),
            awrite(x, "i2be", i8, numbers(ctypes.c_int64, 70000)),
            awrite(x, "committed", f8, numbers(ctypes.c_double, 5.9)),
        ]
        for name, values in [
            ("vascii", ["hey"]),
            ("vutf8", ["héllo"]),
            ("fixedu4", ["héllo"]),
            ("fixed5", ["hello world"]),
            ("fixed5sp", ["hi"]),
            ("fixed5np", ["hi"]),
            ("names", ["ab", "cdef"]),
            ("vnames", ["x", "yz"]),
        ]:
            mtype, buf = strings(h5a.open(x, name.encode()).get_type(), *values)
            took.append(awrite(x, name, mtype, buf))
        root = (ctypes.c_uint64 * 1)()
        assert H5.H5Rcreate(ctypes.cast(root, ctypes.c_void_p), f.id.id, b"/", 0, -1) >= 0
        took.append(awrite(x, "ref", h5t.STD_REF_OBJ, root))
        ct = f["ct"].id
        took.append(awrite(ct, "ti", i8, numbers(ctypes.c_int64, 70000)))
        took.append(awrite(ct, "ts", *strings(h5a.open(ct, b"ts").get_type(), "hey")))
        assert all(took), took
        mtype, buf = strings(string_type(4, h5t.CSET_ASCII), "1", "2", "3")
        assert not awrite(x, "i4x3", mtype, buf)
        mtype, buf = strings(string_type(h5t.VARIABLE, h5t.CSET_ASCII), "7")
        assert not awrite(x, "u1", mtype, buf)


def write_committed(path):
    _conv.unregister_converters()
    with h5py.File(path, "r+") as f:
        del f["tx"]
        assert awrite(f["x"].id, "a", h5t.NATIVE_INT32, numbers(ctypes.c_int32, 5))


def write_vax(path):
    _conv.unregister_converters()
    values = [1.0, -2.5, 0.15625, 3.0e30, 0.0, -0.0]
    with h5py.File(path, "r+") as f:
        host = f["host"].id
        assert awrite(host, "f4", h5t.NATIVE_FLOAT, numbers(ctypes.c_float, *values))
        assert awrite(host, "f8", h5t.NATIVE_DOUBLE, numbers(ctypes.c_double, *values))


def describe(path, *objs):
    with h5py.File(path, "r") as f:
        for obj in objs or ["x"]:
            describe_object(f, f[obj])


def describe_object(f, x):
    print(x.name)
    for name in sorted(x.attrs):
        a = h5a.open(x.id, name.encode())
        t = a.get_type()
        cls = t.get_class()
        info = [name, str(a.shape), str(cls), str(t.get_size())]
        if cls == h5t.STRING:
            info += [str(t.get_cset()),
                     "var" if t.is_variable_str() else str(t.get_strpad())]
        if cls in (h5t.INTEGER, h5t.FLOAT):
            info.append(str(t.get_order()))
        if t.committed():
            info.append(f"committed rc={h5o.get_info(t).rc}")
        if cls == h5t.STRING and t.is_variable_str():
            info.append(repr(np.asarray(x.attrs[name]).tolist()))
        elif cls == h5t.REFERENCE:
            info.append(f[x.attrs[name]].name)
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
    elif sys.argv[1] == "write-committed":
        write_committed(sys.argv[2])
    elif sys.argv[1] == "write-vax":
        write_vax(sys.argv[2])
    elif sys.argv[1] == "describe":
        describe(*sys.argv[2:])

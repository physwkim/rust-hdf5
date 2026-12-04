#!/usr/bin/env python3
"""Generate the fixture of `tests/datatype_references.rs`: object and
attribute references to a committed datatype, which H5Rcreate,
H5Rcreate_object and H5Rcreate_attr take as they take any object
H5G_loc_find reaches, and what libhdf5 reads back from them.

  datatype_references.h5 (made by libhdf5): committed i16 "t" with
      attribute "a", group "g" holding committed u8 "u", dataset "d" [0, 1],
      and references, each to "/t" then "/g/u" unless said:
    attribute "r1" of "/"   H5T_STD_REF_OBJ scalar, "/t"
    attribute "rs" of "/"   H5T_STD_REF_OBJ[2]
    attribute "rg" of "g"   H5T_STD_REF_OBJ[1], "u" made from "g"
    attribute "dr" of "d"   H5T_STD_REF_OBJ[2]
    orefs                   H5T_STD_REF_OBJ[2]
    srefs                   H5T_STD_REF[2], H5Rcreate_object
    arefs                   H5T_STD_REF[1], H5Rcreate_attr of "/t" "a"

describe() prints one line per reference as libhdf5 reads it: where it is,
the name of the object it leads to, that object's type, and an attribute
reference's attribute. h5py cannot read an H5T_STD_REF dataset, so those
are made and read through ctypes. Regenerate:
python3 gen_datatype_references.py  (from this dir). Requires h5py.
"""
import ctypes
import re

import h5py
import numpy as np
from h5py import h5o, h5r, h5s, h5t

NAME = "datatype_references.h5"
OTYPE = {h5o.TYPE_GROUP: "group", h5o.TYPE_DATASET: "dataset",
         h5o.TYPE_NAMED_DATATYPE: "datatype"}


def libhdf5():
    """The libhdf5 h5py runs on, with every call this script makes typed."""
    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps
                    if re.search(r"/libhdf5(-[0-9a-f]+)?\.so", line))
    lib = ctypes.CDLL(path)
    lib.H5open()
    i64, ptr, size = ctypes.c_int64, ctypes.c_void_p, ctypes.c_size_t
    for name, args, res in [
        ("H5Dcreate2", [i64, ctypes.c_char_p, i64, i64, i64, i64, i64], i64),
        ("H5Dopen2", [i64, ctypes.c_char_p, i64], i64),
        ("H5Dget_space", [i64], i64),
        ("H5Dwrite", [i64, i64, i64, i64, i64, ptr], ctypes.c_int),
        ("H5Dread", [i64, i64, i64, i64, i64, ptr], ctypes.c_int),
        ("H5Dclose", [i64], ctypes.c_int),
        ("H5Sclose", [i64], ctypes.c_int),
        ("H5Sget_simple_extent_npoints", [i64], ctypes.c_int64),
        ("H5Rcreate_object", [i64, ctypes.c_char_p, i64, ptr], ctypes.c_int),
        ("H5Rcreate_attr", [i64, ctypes.c_char_p, ctypes.c_char_p, i64, ptr], ctypes.c_int),
        ("H5Rget_type", [ptr], ctypes.c_int),
        ("H5Rget_obj_type3", [ptr, i64, ptr], ctypes.c_int),
        ("H5Rget_obj_name", [ptr, i64, ctypes.c_char_p, size], ctypes.c_ssize_t),
        ("H5Rget_attr_name", [ptr, ctypes.c_char_p, size], ctypes.c_ssize_t),
        ("H5Rdestroy", [ptr], ctypes.c_int),
        ("H5Eset_auto2", [i64, ptr, ptr], ctypes.c_int),
    ]:
        getattr(lib, name).argtypes = args
        getattr(lib, name).restype = res
    lib.H5Eset_auto2(0, None, None)
    return lib


H5 = libhdf5()
STD_REF = ctypes.c_int64.in_dll(H5, "H5T_STD_REF_g").value
REF = 64
OBJECT2, ATTR = 2, 4


def text(get):
    buf = ctypes.create_string_buffer(256)
    return buf.value.decode() if get(buf) >= 0 else "ERR"


def write_std(fid, name, make):
    """H5T_STD_REF dataset `name`, one element per `make` callable."""
    buf = (ctypes.c_ubyte * (len(make) * REF))()
    for i, m in enumerate(make):
        assert m(ctypes.byref(buf, i * REF)) >= 0, name
    space = h5s.create_simple((len(make),))
    did = H5.H5Dcreate2(fid, name.encode(), STD_REF, space.id, 0, 0, 0)
    assert did >= 0 and H5.H5Dwrite(did, STD_REF, 0, 0, 0, buf) >= 0, name
    H5.H5Dclose(did)
    for i in range(len(make)):
        H5.H5Rdestroy(ctypes.byref(buf, i * REF))


def build():
    with h5py.File(NAME, "w", libver="latest") as f:
        f["t"] = np.dtype("<i2")
        f["t"].attrs["a"] = np.int32(1)
        g = f.create_group("g")
        g["u"] = np.dtype("u1")
        f["d"] = np.arange(2)
        t, u = f["t"], f["g/u"]
        f.attrs["r1"] = t.ref
        f.attrs.create("rs", [t.ref, u.ref], dtype=h5py.ref_dtype)
        g.attrs.create("rg", [h5r.create(g.id, b"u", h5r.OBJECT)], dtype=h5py.ref_dtype)
        f["d"].attrs.create("dr", [t.ref, u.ref], dtype=h5py.ref_dtype)
        f.create_dataset("orefs", data=[t.ref, u.ref], dtype=h5py.ref_dtype)
        fid = f.id.id
        write_std(fid, "srefs", [
            lambda p, n=n: H5.H5Rcreate_object(fid, n, 0, p) for n in (b"/t", b"/g/u")])
        write_std(fid, "arefs", [lambda p: H5.H5Rcreate_attr(fid, b"/t", b"a", 0, p)])


def old(f, where, refs):
    return [f"{where}[{i}] {f[r].name} {OTYPE[h5r.get_obj_type(r, f.id)]}"
            for i, r in enumerate(refs)]


def describe(path):
    """One line per reference in an attribute of "/", "d" or "g", or in a
    dataset of the root other than "d", as libhdf5 reads it."""
    lines = []
    with h5py.File(path, "r") as f:
        for owner in ("/", "/d", "/g"):
            attrs = f[owner].attrs
            for name in sorted(attrs):
                refs = np.atleast_1d(attrs[name])
                if refs.dtype == h5py.ref_dtype:
                    lines += old(f, f"{owner}@{name}", refs)
        for name in sorted(f):
            obj = f[name]
            if not isinstance(obj, h5py.Dataset) or name == "d":
                continue
            if obj.id.get_type().equal(h5t.STD_REF_OBJ):
                lines += old(f, name, obj[...])
                continue
            did = H5.H5Dopen2(f.id.id, name.encode(), 0)
            space = H5.H5Dget_space(did)
            n = H5.H5Sget_simple_extent_npoints(space)
            H5.H5Sclose(space)
            buf = (ctypes.c_ubyte * (n * REF))()
            assert H5.H5Dread(did, STD_REF, 0, 0, 0, buf) >= 0, name
            H5.H5Dclose(did)
            for i in range(n):
                r = ctypes.byref(buf, i * REF)
                kind = ctypes.c_int()
                assert H5.H5Rget_obj_type3(r, 0, ctypes.byref(kind)) >= 0, name
                target = text(lambda b: H5.H5Rget_obj_name(r, 0, b, 256))
                if H5.H5Rget_type(r) == ATTR:
                    target += "@" + text(lambda b: H5.H5Rget_attr_name(r, b, 256))
                lines.append(f"{name}[{i}] {target} {OTYPE[kind.value]}")
                H5.H5Rdestroy(r)
    return lines


if __name__ == "__main__":
    build()
    print("\n".join(describe(NAME)))

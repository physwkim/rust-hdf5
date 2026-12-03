#!/usr/bin/env python3
"""Generate the fixtures of `tests/reference_holders.rs`: references whose
holder is deleted, overwritten or rewritten, and references to a committed
datatype deleted in the same session, made and closed by libhdf5. What a
holder held goes with it; what replaces it is what the file keeps.

  reference_holders_<case>.h5 (made by libhdf5): dataset "a" [0, 1, 2, 3]
      with attribute "n", dataset "keep" H5T_STD_REF_OBJ[1] naming "/a",
      and per case:
    deleted      holders of each kind naming "/a", then unlinked: "o"
                 H5T_STD_REF_OBJ, "rr" H5T_STD_REF_DSETREG (element 0),
                 "so" H5T_STD_REF (H5Rcreate_object), "sr" H5T_STD_REF
                 (H5Rcreate_region, element 0), "sa" H5T_STD_REF
                 (H5Rcreate_attr "n"), dataset "x" with attribute "r"
                 H5T_STD_REF_OBJ, group "g" with attribute "r"
    overwritten  attribute "r" of "/" and of group "g", H5T_STD_REF_OBJ
                 naming "/a", each then deleted and created again as
                 uint64 7 (h5py's attrs[...] = ...)
    rewritten    "o" naming "/a", then a null reference written over it;
                 "so" naming "/a" with H5Rcreate_object, then the same
                 element written again with H5Rcreate_region (element 0)
    typedeleted  committed int16 "t", attribute "r" of "/" and "o" naming
                 "/t", "so" the same through H5Rcreate_object; then "t"
                 is unlinked
  reference_holders.txt: "<case>: <describe line>" for each case.

describe() prints one line per reference element as libhdf5 reads it,
holders in path order: where it is, its kind, and the name of the object
it leads to (NULL for a null reference, ERR where the lookup fails, -
where it gives no name), then one line per non-reference attribute "r".
h5py cannot make or read an H5T_STD_REF dataset, so those go through
ctypes. Regenerate: python3 gen_reference_holders.py  (from this dir).
Requires h5py.
"""
import ctypes
import re

import h5py
import numpy as np
from h5py import h5r, h5s, h5t

CASES = ["deleted", "overwritten", "rewritten", "typedeleted"]
PLAN = "reference_holders.txt"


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
        ("H5Rcreate_region", [i64, ctypes.c_char_p, i64, i64, ptr], ctypes.c_int),
        ("H5Rcreate_attr", [i64, ctypes.c_char_p, ctypes.c_char_p, i64, ptr], ctypes.c_int),
        ("H5Rget_type", [ptr], ctypes.c_int),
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
KIND = {2: "obj", 3: "region", 4: "attr"}


def text(get):
    """What `get` puts in a buffer: ERR where it fails, - where it gives an
    empty name, as H5Rget_obj_name does for an object no path reaches."""
    buf = ctypes.create_string_buffer(256)
    if get(buf) < 0:
        return "ERR"
    return buf.value.decode() or "-"


def element0(f):
    """Element 0 of "a", selected."""
    space = f["a"].id.get_space()
    space.select_hyperslab((0,), (1,))
    return space


def write_std(f, name, makes):
    """H5T_STD_REF dataset `name` [1]; each of `makes` makes element 0 from
    the file and is written over it in turn."""
    space = h5s.create_simple((1,))
    did = H5.H5Dcreate2(f.id.id, name.encode(), STD_REF, space.id, 0, 0, 0)
    assert did >= 0, name
    for make in makes:
        buf = (ctypes.c_ubyte * REF)()
        assert make(buf) >= 0, name
        assert H5.H5Dwrite(did, STD_REF, 0, 0, 0, buf) >= 0, name
        H5.H5Rdestroy(buf)
    H5.H5Dclose(did)


def make(f, case):
    """Lay out `case` in `f` and do what it does."""
    fid = f.id.id
    f["a"] = np.arange(4)
    f["a"].attrs["n"] = np.int32(1)
    f.create_dataset("keep", data=[f["a"].ref], dtype=h5py.ref_dtype)

    def obj(name):
        return lambda buf: H5.H5Rcreate_object(fid, name, 0, buf)

    def region(buf):
        # The space is held, so the id handed to ctypes stays open.
        space = element0(f)
        return H5.H5Rcreate_region(fid, b"/a", space.id, 0, buf)

    if case == "deleted":
        f.create_dataset("o", data=[f["a"].ref], dtype=h5py.ref_dtype)
        rr = f.create_dataset("rr", (1,), dtype=h5py.regionref_dtype)
        rr[0] = f["a"].regionref[0:1]
        write_std(f, "so", [obj(b"/a")])
        write_std(f, "sr", [region])
        write_std(f, "sa", [lambda buf: H5.H5Rcreate_attr(fid, b"/a", b"n", 0, buf)])
        x = f.create_dataset("x", data=np.arange(2))
        x.attrs.create("r", [f["a"].ref], dtype=h5py.ref_dtype)
        f.create_group("g").attrs["r"] = f["a"].ref
        for name in ("o", "rr", "so", "sr", "sa", "x", "g"):
            del f[name]
    if case == "overwritten":
        f.attrs["r"] = f["a"].ref
        f.create_group("g").attrs["r"] = f["a"].ref
        f.attrs["r"] = np.uint64(7)
        f["g"].attrs["r"] = np.uint64(7)
    if case == "rewritten":
        o = f.create_dataset("o", data=[f["a"].ref], dtype=h5py.ref_dtype)
        o[0] = h5r.Reference()
        write_std(f, "so", [obj(b"/a"), region])
    if case == "typedeleted":
        f["t"] = np.dtype("<i2")
        f.attrs["r"] = f["t"].ref
        f.create_dataset("o", data=[f["t"].ref], dtype=h5py.ref_dtype)
        write_std(f, "so", [obj(b"/t")])
        del f["t"]


def old(f, r):
    if not r:
        return "NULL"
    try:
        return f[r].name
    except (KeyError, ValueError):
        return "ERR"


def describe(path):
    """`<holder>[i] <kind> <target>`: what each reference element of
    `path` leads to, as libhdf5 reads it, then `<holder>@r = <value>` for
    an attribute "r" that holds no reference."""
    lines = []
    with h5py.File(path, "r") as f:
        holders = [("/", f)]
        f.visititems(lambda name, obj: holders.append(("/" + name, obj)))
        holders.sort(key=lambda h: h[0])
        for name, obj in holders:
            for attr in sorted(obj.attrs):
                if obj.attrs.get_id(attr).get_type().equal(h5t.STD_REF_OBJ):
                    for i, r in enumerate(np.atleast_1d(obj.attrs[attr])):
                        lines.append(f"{name}@{attr}[{i}] obj {old(f, r)}")
                elif attr == "r":
                    lines.append(f"{name}@r = {obj.attrs[attr]}")
            if not isinstance(obj, h5py.Dataset):
                continue
            tid = obj.id.get_type()
            if tid.get_class() != h5t.REFERENCE:
                continue
            if tid.equal(h5t.STD_REF_OBJ) or tid.equal(h5t.STD_REF_DSETREG):
                kind = "obj" if tid.equal(h5t.STD_REF_OBJ) else "region"
                for i, r in enumerate(obj[...]):
                    lines.append(f"{name}[{i}] {kind} {old(f, r)}")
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
                kind = KIND.get(H5.H5Rget_type(r), "?")
                target = text(lambda b: H5.H5Rget_obj_name(r, 0, b, 256))
                if kind == "attr":
                    target += "@" + text(lambda b: H5.H5Rget_attr_name(r, b, 256))
                lines.append(f"{name}[{i}] {kind} {target}")
                H5.H5Rdestroy(r)
    return lines


if __name__ == "__main__":
    plan = []
    for case in CASES:
        name = f"reference_holders_{case}.h5"
        with h5py.File(name, "w", libver="latest") as f:
            make(f, case)
        plan += [f"{case}: {line}" for line in describe(name)]
    open(PLAN, "w").write("\n".join(plan) + "\n")
    print("\n".join(plan))

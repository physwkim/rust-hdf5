#!/usr/bin/env python3
"""Generate the fixtures of `tests/reference_identity.rs`: a reference
names the object its name led to when it was made, as H5Rcreate,
H5Rcreate_object, H5Rcreate_region and H5Rcreate_attr resolve the name to
a token there, so a later rename, relink, delete or new object under the
old name does not move it.

  reference_identity_<case>.h5 (made by libhdf5): group "g" holding a
      reference of each kind, each from its own holder, to TARGET[case]:
    g/o       H5T_STD_REF_OBJ[1]     H5Rcreate(H5R_OBJECT)
    g/rr      H5T_STD_REF_DSETREG[1] H5Rcreate(H5R_DATASET_REGION),
              element 0
    g/so      H5T_STD_REF[1]         H5Rcreate_object
    g/sr      H5T_STD_REF[1]         H5Rcreate_region, element 0
    g/sa      H5T_STD_REF[1]         H5Rcreate_attr of attribute "n"
    g/x@r     attribute "r" of dataset "g/x", H5T_STD_REF_OBJ[1]
  and, unless the case is "renamed", root attribute "r" the same. Then:
    renamed    the target is "." of each holder; "g" is linked as "h"
               and unlinked as "g"
    relinked   the target is "/a", which is linked as "b" and unlinked
    deleted    the target is "/a", which is unlinked
    recreated  as relinked, then a new dataset "/a" [7]
  Every holder, and dataset "a" [0, 1, 2, 3], has attribute "n".
  reference_identity_scale.h5: dimension scale "s" attached to axis 0 of
      "d", then linked as "t" and unlinked as "s".
  reference_identity.txt: "<case>: <describe line>" for each case, then
      "scale: <scales line>".

describe() prints one line per reference element as libhdf5 reads it:
where it is, then the name of the object it leads to (NULL for a null
reference, ERR where the lookup fails, - where it gives no name), and an
attribute reference's attribute. h5py cannot make or
read an H5T_STD_REF dataset, so those go through ctypes. Regenerate:
python3 gen_reference_identity.py  (from this dir). Requires h5py.
"""
import ctypes
import re

import h5py
import numpy as np
from h5py import h5r, h5s, h5t

CASES = ["renamed", "relinked", "deleted", "recreated"]
PLAN = "reference_identity.txt"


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
ATTR = 4


def text(get):
    """What `get` puts in a buffer: ERR where it fails, - where it gives an
    empty name, as H5Rget_obj_name does for an object no path reaches."""
    buf = ctypes.create_string_buffer(256)
    if get(buf) < 0:
        return "ERR"
    return buf.value.decode() or "-"


def element0(dataset):
    """Element 0 of `dataset`'s dataspace, selected."""
    space = dataset.id.get_space()
    space.select_hyperslab((0,), (1,))
    return space


def write_std(g, name, make):
    """H5T_STD_REF dataset `g/name` [1], its element made by `make` from
    the dataset itself; its attribute "n"."""
    space = h5s.create_simple((1,))
    did = H5.H5Dcreate2(g.id.id, name.encode(), STD_REF, space.id, 0, 0, 0)
    assert did >= 0, name
    H5.H5Dclose(did)
    holder = g[name]
    holder.attrs["n"] = np.int32(1)
    buf = (ctypes.c_ubyte * REF)()
    assert make(holder, buf) >= 0, name
    did = H5.H5Dopen2(g.id.id, name.encode(), 0)
    assert H5.H5Dwrite(did, STD_REF, 0, 0, 0, buf) >= 0, name
    H5.H5Dclose(did)
    H5.H5Rdestroy(buf)


def make(f, case):
    """Lay out `case` in `f` and make every reference."""
    f["a"] = np.arange(4)
    f["a"].attrs["n"] = np.int32(1)
    g = f.create_group("g")
    target = b"." if case == "renamed" else b"/a"

    def at(holder):
        return holder if case == "renamed" else f["a"]

    o = g.create_dataset("o", (1,), dtype=h5py.ref_dtype)
    o.attrs["n"] = np.int32(1)
    o[0] = h5r.create(o.id, target, h5r.OBJECT)
    rr = g.create_dataset("rr", (1,), dtype=h5py.regionref_dtype)
    rr.attrs["n"] = np.int32(1)
    rr[0] = h5r.create(rr.id, target, h5r.DATASET_REGION, element0(at(rr)))
    write_std(g, "so", lambda h, buf: H5.H5Rcreate_object(h.id.id, target, 0, buf))

    def region(h, buf):
        # The space is held, so the id handed to ctypes stays open.
        space = element0(at(h))
        return H5.H5Rcreate_region(h.id.id, target, space.id, 0, buf)

    write_std(g, "sr", region)
    write_std(g, "sa", lambda h, buf: H5.H5Rcreate_attr(h.id.id, target, b"n", 0, buf))
    x = g.create_dataset("x", data=np.arange(2))
    x.attrs["n"] = np.int32(1)
    x.attrs.create("r", [h5r.create(x.id, target, h5r.OBJECT)], dtype=h5py.ref_dtype)
    if case != "renamed":
        f.attrs["r"] = f["a"].ref

    if case == "renamed":
        f["h"] = f["g"]
        del f["g"]
    if case in ("relinked", "recreated"):
        f["b"] = f["a"]
    if case != "renamed":
        del f["a"]
    if case == "recreated":
        f["a"] = np.array([7])


def old(f, r):
    if not r:
        return "NULL"
    try:
        return f[r].name
    except (KeyError, ValueError):
        return "ERR"


def describe(path):
    """`<holder>[i] <target>`: what each reference element of `path`
    leads to, as libhdf5 reads it, holders in path order."""
    lines = []
    with h5py.File(path, "r") as f:
        holders = [("/", f)]
        f.visititems(lambda name, obj: holders.append(("/" + name, obj)))
        holders.sort(key=lambda h: h[0])
        for name, obj in holders:
            for attr in sorted(obj.attrs):
                if obj.attrs.get_id(attr).get_type().equal(h5t.STD_REF_OBJ):
                    for i, r in enumerate(np.atleast_1d(obj.attrs[attr])):
                        lines.append(f"{name}@{attr}[{i}] {old(f, r)}")
            if not isinstance(obj, h5py.Dataset):
                continue
            tid = obj.id.get_type()
            if tid.get_class() != h5t.REFERENCE:
                continue
            if tid.equal(h5t.STD_REF_OBJ) or tid.equal(h5t.STD_REF_DSETREG):
                for i, r in enumerate(obj[...]):
                    lines.append(f"{name}[{i}] {old(f, r)}")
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
                target = text(lambda b: H5.H5Rget_obj_name(r, 0, b, 256))
                if H5.H5Rget_type(r) == ATTR:
                    target += "@" + text(lambda b: H5.H5Rget_attr_name(r, b, 256))
                lines.append(f"{name}[{i}] {target}")
                H5.H5Rdestroy(r)
    return lines


def make_scale(f):
    d = f.create_dataset("d", data=np.arange(3))
    s = f.create_dataset("s", data=np.arange(3))
    s.make_scale()
    d.dims[0].attach_scale(s)
    f["t"] = f["s"]
    del f["s"]


def scales(path):
    """The scales on axis 0 of "d", and the datasets the scale "t" lists
    as attached to it, as libhdf5 reads them."""
    with h5py.File(path, "r") as f:
        attached = [s.name for s in f["d"].dims[0].values()]
        listed = [f[r].name for r in f["t"].attrs["REFERENCE_LIST"]["dataset"]]
    return f"d[0] {' '.join(attached)}; t {' '.join(listed)}"


if __name__ == "__main__":
    plan = []
    for case in CASES:
        name = f"reference_identity_{case}.h5"
        with h5py.File(name, "w", libver="latest") as f:
            make(f, case)
        plan += [f"{case}: {line}" for line in describe(name)]
    with h5py.File("reference_identity_scale.h5", "w", libver="latest") as f:
        make_scale(f)
    plan.append(f"scale: {scales('reference_identity_scale.h5')}")
    open(PLAN, "w").write("\n".join(plan) + "\n")
    print("\n".join(plan))

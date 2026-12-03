#!/usr/bin/env python3
"""Generate the fixtures of `tests/dataset_reference_paths.rs`: references
libhdf5 makes with a dataset, or a committed datatype, as the location of
H5Rcreate, H5Rcreate_region and H5Rcreate_attr, where an absolute name
resolves from the root, "." is the location itself and any other relative
name fails, since neither object holds links.

  dataset_reference_paths.h5 (made by libhdf5): dataset "x" [0, 1], group
      "g" holding group "sub", committed datatype "t", attribute "a" on
      "x", "g/sub", "g/orefs" and "g/arefs", and the references below,
      each holding the names that resolved, in NAMES order, made from its
      own holder:
    g/orefs     H5T_STD_REF_OBJ: H5Rcreate(H5R_OBJECT)        kind obj
    g/rrefs     H5T_STD_REF_DSETREG: H5Rcreate(H5R_DATASET_REGION) over
                element 0 of a (2,) dataspace                 kind reg1
    g/srefs     H5T_STD_REF: H5Rcreate_region, the same       kind reg2
    g/arefs     H5T_STD_REF: H5Rcreate_attr of attribute "a"  kind attr
    x@orefs     attribute of "x", H5Rcreate(H5R_OBJECT) from "x"  kind dsattr
    t@orefs     attribute of "t", the same from "t"          kind dtattr
  dataset_reference_paths.txt: "<kind> <name> -> <object or ERR>" per
      name, then describe() of the file.

A region reference to a group is left out: the crate refuses one, which is
not what this fixture is about. h5py cannot read an H5T_STD_REF dataset, so
those are made and read through ctypes. Regenerate:
python3 gen_dataset_reference_paths.py  (from this dir). Requires h5py.
"""
import ctypes
import re

import h5py
import numpy as np
from h5py import h5s

NAME = "dataset_reference_paths.h5"
PLAN = "dataset_reference_paths.txt"
NAMES = ["/x", "/g/sub", ".", "./", "x", "sub", "./x", "nope", "/g/orefs/.", "/x/."]
# kind: (holder, file type) of every reference of that kind.
KINDS = {
    "obj": ("g/orefs", "obj"),
    "reg1": ("g/rrefs", "reg1"),
    "reg2": ("g/srefs", "std"),
    "attr": ("g/arefs", "std"),
    "dsattr": ("x@orefs", "obj"),
    "dtattr": ("t@orefs", "obj"),
}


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
        ("H5Acreate2", [i64, ctypes.c_char_p, i64, i64, i64, i64], i64),
        ("H5Awrite", [i64, i64, ptr], ctypes.c_int),
        ("H5Aclose", [i64], ctypes.c_int),
        ("H5Sclose", [i64], ctypes.c_int),
        ("H5Sget_simple_extent_npoints", [i64], ctypes.c_int64),
        ("H5Rcreate", [ptr, i64, ctypes.c_char_p, ctypes.c_int, i64], ctypes.c_int),
        ("H5Rcreate_region", [i64, ctypes.c_char_p, i64, i64, ptr], ctypes.c_int),
        ("H5Rcreate_attr", [i64, ctypes.c_char_p, ctypes.c_char_p, i64, ptr], ctypes.c_int),
        ("H5Rget_name", [i64, ctypes.c_int, ptr, ctypes.c_char_p, size], ctypes.c_ssize_t),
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
STD_REF_OBJ = ctypes.c_int64.in_dll(H5, "H5T_STD_REF_OBJ_g").value
STD_REF_DSETREG = ctypes.c_int64.in_dll(H5, "H5T_STD_REF_DSETREG_g").value
OBJECT1, REGION1 = 0, 1
SIZE = {"obj": 8, "reg1": 12, "std": 64}
MEM = {"obj": STD_REF_OBJ, "reg1": STD_REF_DSETREG, "std": STD_REF}


def text(get):
    buf = ctypes.create_string_buffer(256)
    return buf.value.decode() if get(buf) >= 0 else "ERR"


def names(kind):
    """The names a reference of `kind` is tried with."""
    return [n for n in NAMES if not (kind.startswith("reg") and n == "/g/sub")]


def create(kind, loc, name, buf, fid, space):
    """Make one reference of `kind` from `loc` into `buf`; its target's name,
    or "ERR" where libhdf5 refuses."""
    n = name.encode()
    if kind in ("obj", "dsattr", "dtattr", "reg1"):
        rtype = REGION1 if kind == "reg1" else OBJECT1
        if H5.H5Rcreate(buf, loc, n, rtype, space if kind == "reg1" else -1) < 0:
            return "ERR"
        return text(lambda b: H5.H5Rget_name(fid, rtype, buf, b, 256))
    if kind == "reg2":
        rc = H5.H5Rcreate_region(loc, n, space, 0, buf)
    else:
        rc = H5.H5Rcreate_attr(loc, n, b"a", 0, buf)
    if rc < 0:
        return "ERR"
    return text(lambda b: H5.H5Rget_obj_name(buf, 0, b, 256))


def make(f, sizes):
    """Lay out `f`, make every reference from its holder, and store the
    ones that resolve; `sizes[kind]` is how many will. Returns the plan
    lines and how many resolved per kind."""
    lines, counts = [], {}
    f["x"] = np.arange(2)
    f.create_group("g").create_group("sub")
    f["t"] = np.dtype("<i2")
    fid = f.id.id
    sel = h5s.create_simple((2,))
    sel.select_hyperslab((0,), (1,))
    for kind, (holder, ftype) in KINDS.items():
        size, mem = SIZE[ftype], MEM[ftype]
        n = max(sizes[kind], 1)
        # The h5py object is held, so the id handed to ctypes stays open.
        owner = f[holder.split("@")[0]] if "@" in holder else None
        if owner is not None:
            did, loc = None, owner.id.id
        else:
            space = h5s.create_simple((n,))
            did = loc = H5.H5Dcreate2(fid, holder.encode(), mem, space.id, 0, 0, 0)
            assert did >= 0, holder
        buf = (ctypes.c_ubyte * (n * size))()
        made = 0
        for name in names(kind):
            at = ctypes.byref(buf, min(made, n - 1) * size)
            got = create(kind, loc, name, at, fid, sel.id)
            lines.append(f"{kind} {name} -> {got}")
            if got != "ERR":
                made += 1
        counts[kind] = made
        if did is not None:
            assert H5.H5Dwrite(did, mem, 0, 0, 0, buf) >= 0, holder
            H5.H5Dclose(did)
        else:
            attr = holder.split("@")[1]
            space = h5s.create_simple((n,))
            aid = H5.H5Acreate2(owner.id.id, attr.encode(), mem, space.id, 0, 0)
            assert aid >= 0 and H5.H5Awrite(aid, mem, buf) >= 0, holder
            H5.H5Aclose(aid)
        if ftype == "std":
            for i in range(min(made, n)):
                H5.H5Rdestroy(ctypes.byref(buf, i * size))
    for obj in ("x", "g/sub", "g/orefs", "g/arefs"):
        f[obj].attrs["a"] = np.int32(1)
    return lines, counts


def build():
    """Make the fixture: a throwaway pass counts what resolves, so every
    holder is made at its final size before any reference names it."""
    with h5py.File("scratch", "w", driver="core", backing_store=False,
                   libver="latest") as f:
        plan, counts = make(f, {kind: 1 for kind in KINDS})
    with h5py.File(NAME, "w", libver="latest") as f:
        again, made = make(f, counts)
    assert (again, made) == (plan, counts)
    return plan


def describe(path):
    """`<holder> <target> ...`: what each reference of `path` leads to, as
    libhdf5 reads it, in element order; an attribute reference adds
    `@<attribute>`."""
    lines = []
    with h5py.File(path, "r") as f:
        fid = f.id.id
        for kind, (holder, ftype) in KINDS.items():
            if "@" in holder:
                obj, attr = holder.split("@")
                if obj not in f or attr not in f[obj].attrs:
                    continue
                got = [f[r].name for r in f[obj].attrs[attr]]
            elif ftype != "std":
                got = [f[r].name for r in f[holder][...]]
            else:
                did = H5.H5Dopen2(fid, holder.encode(), 0)
                space = H5.H5Dget_space(did)
                n = H5.H5Sget_simple_extent_npoints(space)
                H5.H5Sclose(space)
                buf = (ctypes.c_ubyte * (n * 64))()
                assert H5.H5Dread(did, STD_REF, 0, 0, 0, buf) >= 0, holder
                H5.H5Dclose(did)
                got = []
                for i in range(n):
                    r = ctypes.byref(buf, i * 64)
                    name = text(lambda b: H5.H5Rget_obj_name(r, 0, b, 256))
                    if kind == "attr":
                        name += "@" + text(lambda b: H5.H5Rget_attr_name(r, b, 256))
                    got.append(name)
                    H5.H5Rdestroy(r)
            lines.append(" ".join([holder, *got]))
    return lines


if __name__ == "__main__":
    plan = build()
    open(PLAN, "w").write("\n".join(plan + describe(NAME)) + "\n")

#!/usr/bin/env python3
"""Generate the fixture of `tests/attribute_strings.rs`: string attributes
of both string classes, scalar and array, on the root group and on a dataset
"d", and print the bytes libhdf5 reads for each (`H5Aread` into its own
type).

  attribute_strings.h5 (libver earliest), attributes on "/" and "/d":
    fz    fixed 4, null-terminated, ASCII, scalar: b"abc"
    fn    fixed 3, null-padded, ASCII, [2, 2]: b"a", b"bc", b"def", b""
    fs    fixed 4, space-padded, ASCII, [2]: b"ab", b"cdef"
    fu    fixed 6, null-padded, UTF-8, [2]: "é", "żół"
    vs    variable-length UTF-8, scalar: "héllo"
    va    variable-length UTF-8, [3]: "", "x", "日本"
    vb    variable-length ASCII, [2]: b"ok", b"caf\\xe9" (not ASCII)
    fb    fixed 4, null-padded, UTF-8, [1]: b"\\xff\\xfe" (not UTF-8)
    empty variable-length UTF-8, NULL dataspace
    int   int32 [2]

Regenerate with:  python3 gen_attribute_strings.py  (from this dir); with a
file argument it only prints that file's answers.
Requires h5py (libhdf5).
"""
import sys

import h5py
import numpy as np

NAME = "attribute_strings.h5"


def fixed(size, pad, cset):
    t = h5py.h5t.C_S1.copy()
    t.set_size(size)
    t.set_strpad(pad)
    t.set_cset(cset)
    return t


def put(obj, name, tid, shape, data):
    space = h5py.h5s.create_simple(shape) if shape else h5py.h5s.create(h5py.h5s.SCALAR)
    attr = h5py.h5a.create(obj.id, name.encode(), tid, space)
    attr.write(data, mtype=tid)


def vlen(cset):
    t = h5py.h5t.C_S1.copy()
    t.set_size(h5py.h5t.VARIABLE)
    t.set_cset(cset)
    return t


def fill(obj):
    A, U = h5py.h5t.CSET_ASCII, h5py.h5t.CSET_UTF8
    put(obj, "fz", fixed(4, h5py.h5t.STR_NULLTERM, A), (), np.array(b"abc", dtype="S4"))
    put(obj, "fn", fixed(3, h5py.h5t.STR_NULLPAD, A), (2, 2),
        np.array([[b"a", b"bc"], [b"def", b""]], dtype="S3"))
    put(obj, "fs", fixed(4, h5py.h5t.STR_SPACEPAD, A), (2,),
        np.array([b"ab  ", b"cdef"], dtype="S4"))
    put(obj, "fu", fixed(6, h5py.h5t.STR_NULLPAD, U), (2,),
        np.array(["é".encode(), "żół".encode()], dtype="S6"))
    obj.attrs.create("vs", "héllo", dtype=h5py.string_dtype("utf-8"))
    obj.attrs.create("va", ["", "x", "日本"], dtype=h5py.string_dtype("utf-8"))
    obj.attrs.create("vb", [b"ok", b"caf\xe9"], dtype=h5py.string_dtype("ascii"))
    put(obj, "fb", fixed(4, h5py.h5t.STR_NULLPAD, U), (1,),
        np.array([b"\xff\xfe"], dtype="S4"))
    obj.attrs.create("empty", h5py.Empty(h5py.string_dtype("utf-8")))
    obj.attrs["int"] = np.arange(2, dtype="<i4")


def report(path):
    with h5py.File(path, "r") as f:
        print(h5py.version.hdf5_version, path)
        for obj in (f, f["d"]):
            for name in obj.attrs:
                attr = h5py.h5a.open(obj.id, name.encode())
                tid = attr.get_type()
                if attr.get_space().get_simple_extent_type() == h5py.h5s.NULL:
                    print(f"  {obj.name} {name}: NULL")
                    continue
                if tid.get_class() != h5py.h5t.STRING:
                    print(f"  {obj.name} {name}: not a string")
                    continue
                if tid.is_variable_str():
                    value = obj.attrs.get(name)
                    out = [v if isinstance(v, bytes) else v.encode("utf-8", "surrogateescape")
                           for v in np.atleast_1d(np.asarray(value, dtype=object)).ravel()]
                else:
                    raw = np.empty(attr.shape, dtype=f"S{tid.get_size()}")
                    attr.read(raw, mtype=tid)
                    out = [bytes(v) for v in np.atleast_1d(raw).ravel()]
                pad = {0: "nullterm", 1: "nullpad", 2: "spacepad"}.get(
                    None if tid.is_variable_str() else tid.get_strpad(), "vlen")
                print(f"  {obj.name} {name}: {pad} cset {tid.get_cset()} {attr.shape} {out}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1])
    else:
        with h5py.File(NAME, "w", libver="earliest") as f:
            fill(f)
            fill(f.create_dataset("d", data=np.arange(4, dtype="<i4")))
        report(NAME)

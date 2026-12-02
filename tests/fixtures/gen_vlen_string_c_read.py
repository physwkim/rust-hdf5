#!/usr/bin/env python3
"""Generate the fixture of `tests/vlen_string_c_read.rs`, and read vlen
strings the way a C program does: H5Dread / H5Aread into `char *` through a
memory type made from H5T_C_S1 with H5Tset_size(H5T_VARIABLE). h5py reads
them through H5Tget_native_type instead, which also works on a vlen string
whose parent is not H5T_NATIVE_UCHAR; the C read fails on one, "can't
convert datatypes", in libhdf5 1.14.6 and 2.0 alike.

  vlen_string_c_read.h5 (made by libhdf5):
    "ascii", "utf8"    1-D vlen string datasets of STRINGS, each with an
                       attribute of the same name and type holding NOTE.

With paths after "check", every vlen string dataset, and every vlen string
attribute of one or of the root group, of each named file must read through
the C API as h5py reads it, and its parent must be H5T_NATIVE_UCHAR.

Regenerate:  python3 gen_vlen_string_c_read.py  (from this dir); check
another libhdf5 against the files with an argument "check".
Requires h5py (libhdf5).
"""
import ctypes as C
import sys

import h5py

NAME = "vlen_string_c_read.h5"
STRINGS = ["alpha", "beta", "", "gamma delta"]
NOTE = "note"

HID = C.c_int64
H5T_VARIABLE = C.c_size_t(-1).value
H5T_STRING = 3


def libhdf5():
    """The libhdf5 this h5py runs on, as ctypes sees it."""
    with open("/proc/self/maps") as maps:
        paths = {line.split()[-1] for line in maps if "libhdf5" in line}
    (path,) = [p for p in paths if "hdf5_hl" not in p and "libhdf5" in p.split("/")[-1]]
    lib = C.CDLL(path)
    for name in ["H5Fopen", "H5Dopen2", "H5Aopen", "H5Tcopy", "H5Dget_type",
                 "H5Aget_type", "H5Tget_super"]:
        getattr(lib, name).restype = HID
    lib.H5Fopen.argtypes = [C.c_char_p, C.c_uint, HID]
    lib.H5Dopen2.argtypes = [HID, C.c_char_p, HID]
    lib.H5Aopen.argtypes = [HID, C.c_char_p, HID]
    for name in ["H5Tcopy", "H5Dget_type", "H5Aget_type", "H5Tget_super",
                 "H5Tget_class", "H5Tget_cset", "H5Tis_variable_str", "H5Tclose",
                 "H5Dclose", "H5Aclose", "H5Fclose"]:
        getattr(lib, name).argtypes = [HID]
    lib.H5Tset_size.argtypes = [HID, C.c_size_t]
    lib.H5Tset_cset.argtypes = [HID, C.c_int]
    lib.H5Tequal.argtypes = [HID, HID]
    lib.H5Dread.argtypes = [HID, HID, HID, HID, HID, C.c_void_p]
    lib.H5Aread.argtypes = [HID, HID, C.c_void_p]
    lib.H5Eset_auto2.argtypes = [HID, C.c_void_p, C.c_void_p]
    lib.H5Eset_auto2(0, None, None)
    return lib


def c_read(lib, path, holder, name, count):
    """Whether the parent of the type of dataset `name` is H5T_NATIVE_UCHAR,
    and its strings as H5Dread gives a C program, None when the read fails;
    with a `holder`, the same of attribute `name` of that dataset, or of the
    root group when `holder` is "/"."""
    f = lib.H5Fopen(path.encode(), 0, 0)
    assert f >= 0, path
    attr = holder is not None
    if not attr:
        obj = lib.H5Dopen2(f, name.encode(), 0)
    else:
        dset = f if holder == "/" else lib.H5Dopen2(f, holder.encode(), 0)
        obj = lib.H5Aopen(dset, name.encode(), 0)
    ftype = (lib.H5Aget_type if attr else lib.H5Dget_type)(obj)
    parent = lib.H5Tget_super(ftype)
    uchar = HID.in_dll(lib, "H5T_NATIVE_UCHAR_g").value
    native_uchar = lib.H5Tequal(parent, uchar) > 0
    mem = lib.H5Tcopy(HID.in_dll(lib, "H5T_C_S1_g").value)
    lib.H5Tset_size(mem, H5T_VARIABLE)
    lib.H5Tset_cset(mem, lib.H5Tget_cset(ftype))
    buf = (C.c_char_p * count)()
    status = lib.H5Aread(obj, mem, buf) if attr else lib.H5Dread(obj, mem, 0, 0, 0, buf)
    got = None if status < 0 else [buf[i].decode() for i in range(count)]
    for t in (mem, parent, ftype):
        lib.H5Tclose(t)
    if attr:
        lib.H5Aclose(obj)
        if dset != f:
            lib.H5Dclose(dset)
    else:
        lib.H5Dclose(obj)
    lib.H5Fclose(f)
    return native_uchar, got


def build():
    with h5py.File(NAME, "w") as f:
        for name, encoding in (("ascii", "ascii"), ("utf8", "utf-8")):
            dt = h5py.string_dtype(encoding)
            d = f.create_dataset(name, data=STRINGS, dtype=dt)
            d.attrs.create(name, NOTE, dtype=dt)


def check(path):
    lib = libhdf5()
    version = h5py.version.hdf5_version
    def strings(obj, name):
        if h5py.check_string_dtype(obj.attrs.get_id(name).dtype) is None:
            return None
        return [obj.attrs[name]]

    with h5py.File(path, "r") as f:
        objects = [(None, n, list(f[n].asstr()[...])) for n in f
                   if h5py.check_string_dtype(f[n].dtype)]
        objects += [(n, a, strings(f[n], a)) for n in f for a in f[n].attrs]
        objects += [("/", a, strings(f, a)) for a in f.attrs]
    objects = [o for o in objects if o[2] is not None]
    assert objects, path
    for holder, name, want in objects:
        native_uchar, got = c_read(lib, path, holder, name, len(want))
        what = (version, path, holder, name)
        assert native_uchar, what
        assert got == want, (what, got)


if sys.argv[1:2] != ["check"]:
    build()
check(NAME)
for made in sys.argv[2:]:
    check(made)

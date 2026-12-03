#!/usr/bin/env python3
"""Generate the fixtures of `tests/sohm_append.rs`'s committed-type attribute
tests: a committed datatype whose attributes' datatype and dataspace are
shared object header messages.

  sohm_type_attr.h5        : libver latest, one shared-message index for
                             datatype and dataspace messages (min size 0).
  sohm_type_attr_nested.h5 : the same index also taking attribute messages,
                             so "t"'s attributes are themselves shared.
    "t"   a committed int64, attributes "cal" (f8[3] 0.5, 1.5, 2.5) and
          "n" (i8[4] 0..3).
    "d"   int64[4] 0..3, attribute "cal" as on "t".

`replay SRC DST` copies SRC to DST and runs the test's session on it through
libhdf5 at a low bound of v1.10; `report PATH` prints what libhdf5 reads of
the objects. 1.14.6 raises a reopened file's low bound to v1.10 for its
version-3 superblock itself (H5Fsuper.c:464-466 at hdf5_1.14.6); 2.0 does so
only for an SWMR-write open (H5Fsuper.c:453 at eeba6ab8) and would otherwise
encode the session's new dataspaces at version 1.

Regenerate with:  python3 gen_sohm_type_attr.py  (from this dir)
Requires h5py (libhdf5, linked as a shared library).
"""
import ctypes
import re
import shutil
import sys

import h5py
import numpy as np

H5O_SHMESG_SDSPACE_FLAG = 1 << 0x01
H5O_SHMESG_DTYPE_FLAG = 1 << 0x03
H5O_SHMESG_ATTR_FLAG = 1 << 0x0C


def libhdf5():
    """h5py has no binding for H5Pset_shared_mesg_*: the libhdf5 it loaded."""
    for line in open("/proc/self/maps"):
        path = line.split()[-1]
        if re.search(r"/libhdf5[-.][^/]*so", path) and "_hl" not in path:
            return ctypes.CDLL(path)
    raise RuntimeError("no libhdf5 mapped")


def make(name, flags):
    lib = libhdf5()
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_obj_track_times(False)
    assert lib.H5Pset_shared_mesg_nindexes(ctypes.c_int64(fcpl.id), ctypes.c_uint(1)) >= 0
    assert lib.H5Pset_shared_mesg_index(
        ctypes.c_int64(fcpl.id), ctypes.c_uint(0), ctypes.c_uint(flags), ctypes.c_uint(0)) >= 0
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    fapl.set_libver_bounds(h5py.h5f.LIBVER_LATEST, h5py.h5f.LIBVER_LATEST)
    fid = h5py.h5f.create(name.encode(), h5py.h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl)
    with h5py.File(fid) as f:
        f["t"] = np.dtype("<i8")
        f["t"].attrs["cal"] = np.array([0.5, 1.5, 2.5])
        f["t"].attrs["n"] = np.arange(4, dtype="<i8")
        f.create_dataset("d", data=np.arange(4, dtype="<i8"))
        f["d"].attrs["cal"] = np.array([0.5, 1.5, 2.5])


def session(f):
    f.create_dataset("e", data=np.array([7, 8, 9], dtype="<i8"), dtype=f["t"])
    f.attrs["r"] = np.int32(7)
    f["d"].attrs["more"] = np.array([0.5, 1.5, 2.5])


def report(path):
    with h5py.File(path, "r") as f:
        for name in sorted(f):
            obj = f[name]
            data = obj[()].tolist() if isinstance(obj, h5py.Dataset) else "-"
            print(name, data, [(k, v.tolist()) for k, v in sorted(obj.attrs.items())])
        print("/", [(k, v.tolist()) for k, v in sorted(f.attrs.items())])
        if "e" in f:
            assert f["e"].id.get_type().committed()


def main():
    shared = H5O_SHMESG_SDSPACE_FLAG | H5O_SHMESG_DTYPE_FLAG
    make("sohm_type_attr.h5", shared)
    make("sohm_type_attr_nested.h5", shared | H5O_SHMESG_ATTR_FLAG)


if __name__ == "__main__":
    if sys.argv[1:2] == ["replay"]:
        shutil.copy(sys.argv[2], sys.argv[3])
        with h5py.File(sys.argv[3], "r+", libver=("v110", "latest")) as f:
            session(f)
    elif sys.argv[1:2] == ["report"]:
        report(sys.argv[2])
    else:
        main()

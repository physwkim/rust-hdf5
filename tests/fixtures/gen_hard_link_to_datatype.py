#!/usr/bin/env python3
"""Generate the fixtures of `tests/hard_link_to_datatype.rs`: files holding
committed datatypes, to take a new hard link to one, which libhdf5 makes
like a link to any object (`H5L__create_hard` finds the target with
`H5G_loc_find`, H5Lint.c:819 at eeba6ab8) and counts on the type.

  hard_link_to_datatype_v1.h5   : libver earliest.
  hard_link_to_datatype_v2.h5   : libver latest.
  hard_link_to_datatype_sohm.h5 : libver latest, one shared-message index
                                  for datatype and attribute messages.
    "t"     a committed int32 with attribute "a" = 1.
    "g/t2"  a committed float64.
    "d"     int32[4] 0..3 of type "t".

Prints, for each file, what libhdf5 reads after the session the test runs:
`f["lnk"] = f["t"]`, `f["g"]["l2"] = f["g/t2"]`, then commit uint16 as "c"
and `f["c2"] = f["c"]`; after `f["lnk"] = f["t"]` then deleting "t"; and,
for v2, after `f["lnk"] = f["t"]` then starting SWMR writing.

Regenerate with:  python3 gen_hard_link_to_datatype.py  (from this dir)
Requires h5py (libhdf5, linked as a shared library).
"""
import ctypes
import os
import re
import shutil
import subprocess
import sys

import h5py
import numpy as np

H5O_SHMESG_DTYPE_FLAG = 1 << 0x03
H5O_SHMESG_ATTR_FLAG = 1 << 0x0C

STATE = """
import h5py, sys
with h5py.File(sys.argv[1], "r") as f:
    names = [n for n in ["t", "lnk", "g/t2", "g/l2", "c", "c2"] if n in f]
    print([(n, h5py.h5o.get_info(f.id, n.encode()).rc, str(f[n].dtype)) for n in names])
    print([f[a] == f[b] for a, b in [("lnk", "t"), ("g/l2", "g/t2"), ("c2", "c")]
           if a in f and b in f], f["d"][:].tolist(), f["d"].dtype)
"""


def libhdf5():
    """h5py has no binding for H5Pset_shared_mesg_*: the libhdf5 it loaded."""
    for line in open("/proc/self/maps"):
        path = line.split()[-1]
        if re.search(r"/libhdf5[-.][^/]*so", path) and "_hl" not in path:
            return ctypes.CDLL(path)
    raise RuntimeError("no libhdf5 mapped")


def create(out, libver, sohm):
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    if sohm:
        lib = libhdf5()
        assert lib.H5Pset_shared_mesg_nindexes(ctypes.c_int64(fcpl.id), ctypes.c_uint(1)) >= 0
        assert lib.H5Pset_shared_mesg_index(
            ctypes.c_int64(fcpl.id), ctypes.c_uint(0),
            ctypes.c_uint(H5O_SHMESG_DTYPE_FLAG | H5O_SHMESG_ATTR_FLAG), ctypes.c_uint(0)) >= 0
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    bound = {"earliest": h5py.h5f.LIBVER_EARLIEST, "latest": h5py.h5f.LIBVER_LATEST}[libver]
    fapl.set_libver_bounds(bound, h5py.h5f.LIBVER_LATEST)
    fid = h5py.h5f.create(out.encode(), h5py.h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl)
    with h5py.File(fid) as f:
        f["t"] = np.dtype("<i4")
        f["t"].attrs["a"] = np.int32(1)
        f.create_group("g")
        f["g/t2"] = np.dtype("<f8")
        f.create_dataset("d", data=np.arange(4, dtype="<i4"), dtype=f["t"])


def state(path):
    return subprocess.run([sys.executable, "-I", "-c", STATE, path], check=True,
                          capture_output=True, text=True).stdout.rstrip()


print(h5py.version.hdf5_version, file=sys.stderr)
for stem, libver, sohm in [("hard_link_to_datatype_v1", "earliest", False),
                           ("hard_link_to_datatype_v2", "latest", False),
                           ("hard_link_to_datatype_sohm", "latest", True)]:
    create(f"{stem}.h5", libver, sohm)
    shutil.copy(f"{stem}.h5", "linked.h5")
    with h5py.File("linked.h5", "r+") as f:
        f["lnk"] = f["t"]
        f["g"]["l2"] = f["g/t2"]
        f["c"] = np.dtype("<u2")
        f["c2"] = f["c"]
    shutil.copy(f"{stem}.h5", "deleted.h5")
    with h5py.File("deleted.h5", "r+") as f:
        f["lnk"] = f["t"]
        del f["t"]
    print(stem)
    print(state("linked.h5"))
    print(state("deleted.h5"))
    if stem.endswith("v2"):
        shutil.copy(f"{stem}.h5", "swmr.h5")
        with h5py.File("swmr.h5", "r+", libver="latest") as f:
            f["lnk"] = f["t"]
            f.swmr_mode = True
        print(state("swmr.h5"))
        os.remove("swmr.h5")
os.remove("linked.h5")
os.remove("deleted.h5")

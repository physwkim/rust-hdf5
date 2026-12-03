#!/usr/bin/env python3
"""Generate the fixtures of `tests/extension_in_place.rs`: a file whose
superblock extension holds only a B-tree rank message, which no session
changes. libhdf5 1.14.6 and 2.0 leave it where it is, writing back only what
loading it changed (H5Ocache.c:1541-1549 at eeba6ab8), as it does any header.

  extension_in_place.h5 : libver latest, H5Pset_istore_k 64, so the
                          extension holds the B-tree 'K' values message;
                          dataset "d" int32[4] 0..3.
  extension_in_place_split.h5 : the same, the extension's null message split
                          in two.
  extension_in_place_split_libhdf5.h5 : that file after a read-write open
                          that only closes it, through libhdf5's C API.

h5py has no binding for H5Pset_istore_k, so it is called through ctypes on
the libhdf5 h5py loaded. Prints the extension's blocks, for the test.

Regenerate with:  python3 gen_extension_in_place.py  (from this dir)
Requires h5py (libhdf5, linked as a shared library).
"""
import ctypes
import os
import re
import shutil
import struct

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_null_message_write_back.py")).read()
exec(src[:src.index("OPENED = ")])
OUT = "extension_in_place.h5"
SPLIT = "extension_in_place_split.h5"


def libhdf5():
    for line in open("/proc/self/maps"):
        path = line.split()[-1]
        if re.search(r"/libhdf5[-.][^/]*so", path) and "_hl" not in path:
            return ctypes.CDLL(path)
    raise RuntimeError("no libhdf5 mapped")


fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
assert libhdf5().H5Pset_istore_k(ctypes.c_int64(fcpl.id), ctypes.c_uint(64)) >= 0
fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
fapl.set_libver_bounds(h5py.h5f.LIBVER_LATEST, h5py.h5f.LIBVER_LATEST)
fid = h5py.h5f.create(OUT.encode(), h5py.h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl)
with h5py.File(fid) as f:
    f.create_dataset("d", data=np.arange(4, dtype="<i4"))
b = bytearray(open(OUT, "rb").read())
ext = struct.unpack_from("<Q", b, 20)[0]
patch(b, ext, "any")
open(SPLIT, "wb").write(b)

closed = SPLIT.replace(".h5", "_libhdf5.h5")
shutil.copy(SPLIT, closed)
h5py.h5f.open(closed.encode(), h5py.h5f.ACC_RDWR).close()
after = open(closed, "rb").read()
blocks = [(c[0], c[1]) for c in chunks(b, ext)[0]]
assert [i for i in range(len(b)) if b[i] != after[i]], "libhdf5 changed nothing"
assert all(b[i] == after[i] for i in range(len(b))
           if not any(a <= i < a + n for a, n in blocks)), "libhdf5 changed more"
print(h5py.version.hdf5_version, "extension", blocks)

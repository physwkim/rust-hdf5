#!/usr/bin/env python3
"""Generate the fixture of `tests/sohm_heap_block.rs`: attributes kept in
the shared-message heap, one block of which does not read; libhdf5 reads a
shared message through only the block holding it.

  sohm_heap_block.h5 : libver latest, one shared-message index for attribute
                       messages (min size 0). Groups "g00".."g29", each with
                       one attribute "a" of 16 int64, 1000 * i + 0..15. The
                       second direct block of the shared-message heap (by
                       heap offset) has its signature broken.

h5py has no binding for H5Pset_shared_mesg_*, so they are called through
ctypes on the libhdf5 h5py loaded.

Regenerate with:  python3 gen_sohm_heap_block.py  (from this dir)
Requires h5py (libhdf5, linked as a shared library).
"""
import ctypes
import os
import re
import struct
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_unread_links import smash  # noqa: E402

NAME = "sohm_heap_block.h5"
COUNT = 30
H5O_SHMESG_ATTR_FLAG = 1 << 0x0C


def libhdf5():
    import h5py.h5fd as mod

    for line in open("/proc/self/maps"):
        path = line.split()[-1]
        if re.search(r"/libhdf5[-.][^/]*so", path) and "_hl" not in path:
            return ctypes.CDLL(path)
    raise RuntimeError(f"no libhdf5 mapped beside {mod.__file__}")


def main():
    lib = libhdf5()
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_obj_track_times(False)
    assert lib.H5Pset_shared_mesg_nindexes(ctypes.c_int64(fcpl.id), ctypes.c_uint(1)) >= 0
    assert lib.H5Pset_shared_mesg_index(
        ctypes.c_int64(fcpl.id), ctypes.c_uint(0), ctypes.c_uint(H5O_SHMESG_ATTR_FLAG),
        ctypes.c_uint(0)) >= 0
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    fapl.set_libver_bounds(h5py.h5f.LIBVER_LATEST, h5py.h5f.LIBVER_LATEST)
    fid = h5py.h5f.create(NAME.encode(), h5py.h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl)
    with h5py.File(fid) as f:
        for i in range(COUNT):
            f.create_group(f"g{i:02d}").attrs["a"] = np.arange(16, dtype="<i8") + 1000 * i

    b = bytearray(open(NAME, "rb").read())
    # The master table's one index, after its signature: version, type,
    # flags, min size, list max, B-tree min, count, index address, then
    # its heap's.
    smtb = b.find(b"SMTB")
    heap = struct.unpack_from("<Q", b, smtb + 4 + 1 + 1 + 2 + 4 + 2 + 2 + 2 + 8)[0]
    assert b[heap:heap + 4] == b"FRHP"
    blocks = sorted((struct.unpack_from("<I", b, m.start() + 13)[0], m.start())
                    for m in re.finditer(b"FHDB", bytes(b))
                    if struct.unpack_from("<Q", b, m.start() + 5)[0] == heap)
    assert len(blocks) >= 3, blocks
    smash(b, blocks[1][1], b"FHDB")
    open(NAME, "wb").write(b)


if __name__ == "__main__":
    main()

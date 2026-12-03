#!/usr/bin/env python3
"""Generate the fixtures of `tests/sohm_type_write_back.rs`: a committed
datatype whose header loading with the file open for writing changes, in a
file with a shared-message table, which a write session's reopen lays out
afresh, and the same file after libhdf5 opened it read-write and closed.

  sohm_type_write_back.h5 : libver latest, one shared-message index, for
                            filter pipelines (none in the file).
    "t"   a committed int64 whose attribute message is made a null, split.
    "d"   int64[4] 0..3 of type "t".
  sohm_type_write_back_libhdf5.h5 : the file after h5py read "d" read-write,
                            which loads "t" (H5O__shared_read), and closed.

Prints the blocks of "t"'s header, for the test.

Regenerate with:  python3 gen_sohm_type_write_back.py  (from this dir)
Requires h5py (libhdf5, linked as a shared library).
"""
import ctypes
import os
import re
import shutil

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_null_message_write_back.py")).read()
exec(src[:src.index("OPENED = ")])
OUT = "sohm_type_write_back.h5"
H5O_SHMESG_PLINE_FLAG = 1 << 0x0B


def libhdf5():
    """h5py has no binding for H5Pset_shared_mesg_*: the libhdf5 it loaded."""
    for line in open("/proc/self/maps"):
        path = line.split()[-1]
        if re.search(r"/libhdf5[-.][^/]*so", path) and "_hl" not in path:
            return ctypes.CDLL(path)
    raise RuntimeError("no libhdf5 mapped")


def main():
    lib = libhdf5()
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_obj_track_times(False)
    assert lib.H5Pset_shared_mesg_nindexes(ctypes.c_int64(fcpl.id), ctypes.c_uint(1)) >= 0
    assert lib.H5Pset_shared_mesg_index(
        ctypes.c_int64(fcpl.id), ctypes.c_uint(0), ctypes.c_uint(H5O_SHMESG_PLINE_FLAG),
        ctypes.c_uint(0)) >= 0
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    fapl.set_libver_bounds(h5py.h5f.LIBVER_LATEST, h5py.h5f.LIBVER_LATEST)
    fid = h5py.h5f.create(OUT.encode(), h5py.h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl)
    with h5py.File(fid) as f:
        f["t"] = np.dtype("<i8")
        # Before the attribute: the count message "d" adds then goes where
        # the attribute would leave a gap, which beside a null is refused
        # (H5Ocache.c:1514).
        f.create_dataset("d", data=np.arange(4, dtype="<i8"), dtype=f["t"])
        f["t"].attrs["x"] = np.arange(4, dtype="<f8")
    with h5py.File(OUT, "r") as f:
        addr = h5py.h5g.get_objinfo(f.id, b"t").objno[0]
    b = bytearray(open(OUT, "rb").read())
    patch(b, addr, "any", of_type=0x0C)
    open(OUT, "wb").write(b)

    closed = OUT.replace(".h5", "_libhdf5.h5")
    shutil.copy(OUT, closed)
    with h5py.File(closed, "r+") as f:
        assert list(f["d"][:]) == [0, 1, 2, 3]
    after = open(closed, "rb").read()
    blocks = [(c[0], c[1]) for c in chunks(b, addr)[0]]
    assert any(b[a:a + n] != after[a:a + n] for a, n in blocks)
    print(f"{h5py.version.hdf5_version}: \"t\" {blocks}")


if __name__ == "__main__":
    main()

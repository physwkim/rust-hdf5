#!/usr/bin/env python3
"""Generate the fixture of `tests/point_selection_empty.rs`.

  point_selection_empty.h5 (libver v112):
    "t": int32 0..8.
    "r": one region reference to the points (1,) and (5,) of t, stored in
      the global heap as a version-2 point selection whose point count is
      then patched to 0. The global heap carries no checksum.

H5Sselect_elements refuses a list of no points (H5Spoint.c:2472-2473 at
eeba6ab8), but H5S__point_deserialize decodes a stored one: libhdf5 1.14.6
and 2.0 read "r" as empty, and refuse to make a reference of it again.

Run with h5py on libhdf5 2.0 first, then on 1.14.6 (whose file is kept):
  python3 gen_point_selection_empty.py  (from this dir)
"""
import h5py
import numpy as np

NAME = "point_selection_empty.h5"
POINTS = 1

with h5py.File(NAME, "w", libver="v112") as f:
    t = f.create_dataset("t", data=np.arange(8, dtype="<i4"))
    r = f.create_dataset("r", (1,), dtype=h5py.regionref_dtype)
    s = t.id.get_space()
    s.select_elements([(1,), (5,)])
    r[0] = h5py.h5r.create(t.id, b".", h5py.h5r.DATASET_REGION, s)

buf = bytearray(open(NAME, "rb").read())
heap = buf.find(b"GCOL")
assert heap > 0 and buf.find(b"GCOL", heap + 1) < 0
sel = heap + 16 + 16 + 8  # collection header, object header, dataset address
assert int.from_bytes(buf[sel:sel + 4], "little") == POINTS
assert int.from_bytes(buf[sel + 4:sel + 8], "little") == 2
enc = buf[sel + 8]
assert int.from_bytes(buf[sel + 9:sel + 13], "little") == 1
count = sel + 13
assert int.from_bytes(buf[count:count + enc], "little") == 2
buf[count:count + enc] = bytes(enc)
open(NAME, "wb").write(buf)

with h5py.File(NAME, "r") as f:
    print(h5py.version.hdf5_version, f["t"][f["r"][0]])

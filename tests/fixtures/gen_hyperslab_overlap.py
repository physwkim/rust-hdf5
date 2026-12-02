#!/usr/bin/env python3
"""Generate the fixture of `tests/hyperslab_overlap.rs`.

  hyperslab_overlap.h5 (libver v112):
    "t": int32 0..8.
    "r": one region reference to t[0:6:2], which libhdf5 stores in the
      global heap as a regular hyperslab (start 0, stride 2, count 3,
      block 1); the stride and block are then patched to 1 and 2, so the
      three blocks overlap. The global heap carries no checksum.

H5S__hyper_deserialize builds a stored regular hyperslab through
H5S_select_hyperslab, which refuses overlapping blocks (H5Shyper.c:10036-10038
at eeba6ab8): libhdf5 1.14.6 and 2.0 refuse to dereference "r".

Run with h5py on libhdf5 2.0 first, then on 1.14.6 (whose file is kept):
  python3 gen_hyperslab_overlap.py  (from this dir)
"""
import h5py
import numpy as np

NAME = "hyperslab_overlap.h5"
HYPERSLAB, REGULAR = 2, 0x01

with h5py.File(NAME, "w", libver="v112") as f:
    t = f.create_dataset("t", data=np.arange(8, dtype="<i4"))
    r = f.create_dataset("r", (1,), dtype=h5py.regionref_dtype)
    r[0] = t.regionref[0:6:2]

buf = bytearray(open(NAME, "rb").read())
heap = buf.find(b"GCOL")
assert heap > 0 and buf.find(b"GCOL", heap + 1) < 0
sel = heap + 16 + 16 + 8  # collection header, object header, dataset address
assert int.from_bytes(buf[sel:sel + 4], "little") == HYPERSLAB
assert buf[sel + 8] & REGULAR, "not stored as a regular hyperslab"
enc = buf[sel + 9]
assert int.from_bytes(buf[sel + 10:sel + 14], "little") == 1
start, stride, count, block = (sel + 14 + i * enc for i in range(4))
assert [int.from_bytes(buf[p:p + enc], "little") for p in (start, stride, count, block)] == [0, 2, 3, 1]
buf[stride:stride + enc] = (1).to_bytes(enc, "little")
buf[block:block + enc] = (2).to_bytes(enc, "little")
open(NAME, "wb").write(buf)

with h5py.File(NAME, "r") as f:
    try:
        print(h5py.version.hdf5_version, f["t"][f["r"][0]])
    except Exception as e:
        print(h5py.version.hdf5_version, type(e).__name__, e)

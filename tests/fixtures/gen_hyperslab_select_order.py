#!/usr/bin/env python3
"""Generate the fixture of `tests/hyperslab_select_order.rs`.

  hyperslab_select_order.h5 (libver v112):
    "t": int32 (8, 8), 0..64.
    one H5R_DATASET_REGION reference over "t" per dataset of CASES, each
      made from start (0, 0), stride (4, 4), count (2, 2), block (1, 1), so
      stored as a version-3 regular hyperslab of 2-byte fields; then the
      fields CASES names are patched (0xffff is H5S_UNLIMITED at that
      width). The global heap carries no checksum.

H5S__hyper_deserialize hands a stored regular hyperslab to
H5S_select_hyperslab (H5Shyper.c:4430 at eeba6ab8), which checks one
dimension at a time: overlapping blocks, then a zero count or block, which
makes the selection none whatever the later dimensions hold, then a second
unlimited dimension (H5Shyper.c:10035-10077).

Run with h5py on libhdf5 2.0 first, then on 1.14.6 (whose file is kept):
  python3 gen_hyperslab_select_order.py  (from this dir)
"""
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))

import h5py
import numpy as np

from region_refs import dereference, elements

NAME = "hyperslab_select_order.h5"
U16 = 0xFFFF
# (dimension, field) -> value; fields are start, stride, count, block.
CASES = {
    "plain": {},
    "zero_overlap": {(0, "count"): 0, (1, "block"): 5},
    "overlap_zero": {(0, "block"): 5, (1, "count"): 0},
    "two_unlim": {(0, "count"): U16, (1, "count"): U16},
    "zero_unlim": {(0, "count"): 0, (1, "count"): U16},
}
FIELDS = ["start", "stride", "count", "block"]

with h5py.File(NAME, "w", libver="v112") as f:
    t = f.create_dataset("t", data=np.arange(64, dtype="<i4").reshape(8, 8))
    for name in CASES:
        s = t.id.get_space()
        s.select_hyperslab((0, 0), (2, 2), stride=(4, 4), block=(1, 1))
        r = f.create_dataset(name, (1,), dtype=h5py.regionref_dtype)
        r[0] = h5py.h5r.create(t.id, b".", h5py.h5r.DATASET_REGION, s)

buf = bytearray(open(NAME, "rb").read())


def object_offset(collection, index):
    assert buf[collection:collection + 4] == b"GCOL"
    p = collection + 16
    while True:
        i = int.from_bytes(buf[p:p + 2], "little")
        n = int.from_bytes(buf[p + 8:p + 16], "little")
        assert i != 0, index
        if i == index:
            return p + 16
        p += 16 + (n + 7) // 8 * 8


for name, patch in CASES.items():
    (e,) = elements(NAME, name)
    sel = object_offset(int.from_bytes(e[:8], "little"), int.from_bytes(e[8:12], "little")) + 8
    head = bytes(buf[sel:sel + 14])
    assert head == bytes.fromhex("02000000030000000102") + (2).to_bytes(4, "little"), head.hex()
    for (dim, field), value in patch.items():
        at = sel + 14 + (dim * 4 + FIELDS.index(field)) * 2
        buf[at:at + 2] = value.to_bytes(2, "little")
open(NAME, "wb").write(buf)

for name in CASES:
    print(h5py.version.hdf5_version, name, dereference(NAME, "t", name))

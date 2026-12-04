#!/usr/bin/env python3
"""Generate the fixture of `tests/delete_unreadable_storage.rs`: datasets
whose storage a delete has to read, with a part that does not read.

  delete_unreadable_storage.h5 (libver latest):
    "ea"   : int32[100], max unlimited, in chunks of 1, values 0..100, under
             an extensible array; the third data block's signature is broken,
             so chunks 36..68 do not read and chunks 0..36 do.
    "g/ea" : the same dataset inside group "g", broken the same way.
    "s"    : vlen strings ["a", "bb", "ccc"], contiguous, in a global heap
             collection whose signature is broken.
    /@t    : the vlen string "old", the fourth object of that collection.

Regenerate with:  python3 gen_delete_unreadable_storage.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py
import numpy as np

OUT = "delete_unreadable_storage.h5"

with h5py.File(OUT, "w", libver="latest") as f:
    for name in ("ea", "g/ea"):
        f.create_dataset(name, data=np.arange(100, dtype="<i4"), chunks=(1,), maxshape=(None,))
    f.create_dataset("s", data=["a", "bb", "ccc"], dtype=h5py.string_dtype())
    f.attrs["t"] = "old"

data = bytearray(open(OUT, "rb").read())

# Every extensible array data block: "EADB", version, client id, then the
# address of its array's header.
blocks = {}
at = data.find(b"EADB")
while at >= 0:
    header = int.from_bytes(data[at + 6:at + 14], "little")
    blocks.setdefault(header, []).append(at)
    at = data.find(b"EADB", at + 1)
assert len(blocks) == 2, blocks
for found in blocks.values():
    third = sorted(found)[2]
    data[third:third + 4] = b"EADX"

assert data.count(b"GCOL") == 1
at = data.find(b"GCOL")
data[at:at + 4] = b"GCOX"

open(OUT, "wb").write(data)

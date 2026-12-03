#!/usr/bin/env python3
"""Generate the fixtures of `tests/unallocated_chunk_index.rs`: chunked int32
datasets never written, whose chunk index libhdf5 has not created, so the
layout records an undefined index address (`H5D__alloc_storage` creates it
with the first chunk).

  unallocated_chunk_index.h5    : libver latest, shape (2, 3):
                                  "bt2" maxshape (None, None), chunks (1, 1);
                                  "ea" maxshape (None, 3), chunks (1, 1);
                                  "fa" maxshape (4, 3), chunks (1, 1);
                                  "single" chunks (2, 3).
  unallocated_chunk_index_gz.h5 : the same four, gzip-compressed.
  unallocated_chunk_index_early.h5 : early allocation, (0, 3) in chunks of
                                  (1, 1): "bt2" maxshape (None, None), "ea"
                                  maxshape (None, 3). An empty extent
                                  allocates nothing even then.
  unallocated_chunk_index_v1.h5 : libver earliest, the version-1 B-tree:
                                  "bt1" and "bt1_gz", shape (2, 3), maxshape
                                  (None, None), chunks (1, 1).

Each file is then opened read-write and closed by libhdf5 itself, which
leaves it byte-identical; the script checks that.

Regenerate with:  python3 gen_unallocated_chunk_index.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py

LATEST = "unallocated_chunk_index.h5"
GZ = "unallocated_chunk_index_gz.h5"
EARLY = "unallocated_chunk_index_early.h5"
V1 = "unallocated_chunk_index_v1.h5"

for name, gz in ((LATEST, None), (GZ, "gzip")):
    with h5py.File(name, "w", libver="latest") as f:
        f.create_dataset("bt2", shape=(2, 3), maxshape=(None, None),
                         chunks=(1, 1), dtype="<i4", compression=gz)
        f.create_dataset("ea", shape=(2, 3), maxshape=(None, 3),
                         chunks=(1, 1), dtype="<i4", compression=gz)
        f.create_dataset("fa", shape=(2, 3), maxshape=(4, 3),
                         chunks=(1, 1), dtype="<i4", compression=gz)
        f.create_dataset("single", shape=(2, 3), chunks=(2, 3),
                         dtype="<i4", compression=gz)

with h5py.File(EARLY, "w", libver="latest") as f:
    U = h5py.h5s.UNLIMITED
    for name, maxshape in ((b"bt2", (U, U)), (b"ea", (U, 3))):
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((1, 1))
        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
        h5py.h5d.create(f.id, name, h5py.h5t.STD_I32LE,
                        h5py.h5s.create_simple((0, 3), maxshape), dcpl=dcpl)

with h5py.File(V1, "w", libver="earliest") as f:
    for gz in (None, "gzip"):
        f.create_dataset("bt1" + ("_gz" if gz else ""), shape=(2, 3),
                         maxshape=(None, None), chunks=(1, 1), dtype="<i4",
                         compression=gz)

for name in (LATEST, GZ, EARLY, V1):
    before = open(name, "rb").read()
    h5py.File(name, "r+").close()
    assert open(name, "rb").read() == before, name

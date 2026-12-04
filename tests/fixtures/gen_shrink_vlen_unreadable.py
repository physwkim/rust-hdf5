#!/usr/bin/env python3
"""Generate the fixtures of `tests/shrink_vlen_unreadable.rs`: vlen string
datasets whose shrink strands elements naming heap objects that do not read,
or chunks whose bytes do not decode.

Each file holds four chunked vlen string datasets, one per chunk index:
    "v1"  : 16 strings "s00".."s15", chunks of 4, version 1 B-tree (made
            while the file's format bound is the earliest)
    "ea"  : the same, extensible array (unlimited maximum shape)
    "fa"  : the same, fixed array (maximum shape 16)
    "bt2" : 4 x 16 strings, chunks of 4 x 4, version 2 B-tree

  shrink_vlen_unreadable_heap.h5  : uncompressed; every global heap
                                    collection's signature is broken.
  shrink_vlen_unreadable_chunk.h5 : deflate; the last chunk along the
                                    shrunk dimension of each dataset holds
                                    bytes that do not inflate, so only a
                                    shrink that leaves it wholly outside
                                    succeeds in libhdf5.

Regenerate with:  python3 gen_shrink_vlen_unreadable.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py
import numpy as np

STRINGS = [f"s{i:02d}" for i in range(16)]


def make(out, deflate):
    kw = {"compression": "gzip"} if deflate else {}
    dt = h5py.string_dtype()
    with h5py.File(out, "w", libver="earliest") as f:
        f.create_dataset("v1", data=STRINGS, dtype=dt, chunks=(4,), maxshape=(None,), **kw)
    with h5py.File(out, "a", libver="latest") as f:
        f.create_dataset("ea", data=STRINGS, dtype=dt, chunks=(4,), maxshape=(None,), **kw)
        f.create_dataset("fa", data=STRINGS, dtype=dt, chunks=(4,), maxshape=(16,), **kw)
        f.create_dataset("bt2", data=np.array([STRINGS] * 4, dtype=object), dtype=dt,
                         chunks=(4, 4), maxshape=(None, None), **kw)
        last = {}
        for name in ("v1", "ea", "fa", "bt2"):
            at = (12,) if f[name].ndim == 1 else (0, 12)
            info = f[name].id.get_chunk_info_by_coord(at)
            last[name] = (info.byte_offset, info.size)
    data = bytearray(open(out, "rb").read())
    for sig in (b"EAHD", b"FAHD", b"BTHD", b"TREE"):
        assert sig in data, sig
    if deflate:
        for at, size in last.values():
            data[at:at + size] = b"\xff" * size
    else:
        assert data.count(b"GCOL") >= 1
        data = data.replace(b"GCOL", b"GCOX")
    open(out, "wb").write(data)


make("shrink_vlen_unreadable_heap.h5", deflate=False)
make("shrink_vlen_unreadable_chunk.h5", deflate=True)

#!/usr/bin/env python3
"""Generate `chunk_past_4gib.h5` for `tests/chunk_past_4gib.rs`.

Chunks past 4 GiB, which libhdf5 2.0 creates only at the V200 bound, as a
version-5 data layout message (H5D__chunk_construct, H5Dchunk.c:915-923 at
eeba6ab8): "dim32" has a chunk dimension of 2^32, "elems32" a chunk of
2^32 + 2^16 elements, "bytes4g" a chunk of 2^30 four-byte elements. 2.0
opens all three; 1.14.6 refuses them ("bad version number for layout
message"). "edge" is a chunk of 2^32 - 1 bytes, a version-4 message both
open. Nothing is written, so no chunk is allocated.

Regenerate with:  python3 tests/fixtures/gen_chunk_past_4gib.py  (from this
dir). Requires h5py on libhdf5 2.0; 1.14.6 refuses these chunks.
"""
import h5py

with h5py.File("chunk_past_4gib.h5", "w", libver="latest") as f:
    for name, shape, chunk, dtype in (
        ("dim32", (2**33,), (2**32,), "u1"),
        ("elems32", (65536, 65537), (65536, 65537), "u1"),
        ("bytes4g", (2**30,), (2**30,), "u4"),
        ("edge", (2**32 - 1,), (2**32 - 1,), "u1"),
    ):
        f.create_dataset(name, shape=shape, chunks=chunk, dtype=dtype, maxshape=(None,) * len(shape))
print("generated chunk_past_4gib.h5")

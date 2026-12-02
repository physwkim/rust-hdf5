#!/usr/bin/env python3
"""Generate `gcol_size_past_size_t.h5` for `tests/decoded_length_past_size_t.rs`.

A libver="earliest" file whose variable-length string dataset "s" keeps its
strings in one global heap collection; the collection header then records its
size plus 2**32, a length a 32-bit `size_t` cannot hold and whose low 32 bits
are the real size. Global heap collections carry no checksum, so nothing is
resealed.

Regenerate with:  python3 gen_gcol_size_past_size_t.py  (from this dir)
Requires h5py (libhdf5).
"""
import struct

import h5py

NAME = "gcol_size_past_size_t.h5"
with h5py.File(NAME, "w", libver="earliest") as f:
    f.create_dataset("s", data=["alpha", "beta", "gamma"], dtype=h5py.string_dtype())
b = bytearray(open(NAME, "rb").read())
hits = [i for i in range(len(b) - 16) if b[i:i + 5] == b"GCOL\x01"]
assert len(hits) == 1, hits
size = struct.unpack_from("<Q", b, hits[0] + 8)[0]
assert hits[0] + size <= len(b)
struct.pack_into("<Q", b, hits[0] + 8, size + 2**32)
open(NAME, "wb").write(b)

try:
    with h5py.File(NAME, "r") as f:
        f["s"][...]
except OSError as e:
    print(f"{h5py.version.hdf5_version}: refused: {e}")
else:
    raise SystemExit("read")
print(f"generated {NAME}: collection at {hits[0]}, size {size} + 2**32")

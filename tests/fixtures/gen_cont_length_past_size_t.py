#!/usr/bin/env python3
"""Generate `cont_length_past_size_t.h5` for `tests/read_length_past_size_t.rs`.

A libver="earliest" file whose dataset "d" holds enough attributes for a
continuation block in its version-1 object header; the continuation message
then records the block's length plus 2**32, a length a 32-bit `size_t`
cannot hold and whose low 32 bits are the real length. Version-1 headers
carry no checksum, so nothing is resealed.

Regenerate with:  python3 gen_cont_length_past_size_t.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import struct

import h5py
import numpy as np

NAME = "cont_length_past_size_t.h5"
with h5py.File(NAME, "w", libver="earliest") as f:
    d = f.create_dataset("d", data=np.arange(10, dtype="i4"))
    for i in range(16):
        d.attrs[f"a{i:02}"] = np.full(8, i, dtype="i8")
b = bytearray(open(NAME, "rb").read())
# A version-1 continuation message: type 0x10, size 16, flags 0, then the
# block's address and length, both inside the file. Only "d" has any, and
# the first is in its header's first chunk.
head = struct.pack("<HHB3x", 0x10, 16, 0)
hits = [i + 8 for i in range(len(b) - 24) if b[i:i + 8] == head
        and sum(struct.unpack("<QQ", b[i + 8:i + 24])) <= len(b)]
assert hits, hits
addr, length = struct.unpack("<QQ", b[hits[0]:hits[0] + 16])
b[hits[0] + 8:hits[0] + 16] = struct.pack("<Q", length + 2**32)
open(NAME, "wb").write(b)
assert os.path.getsize(NAME) < 2**32

with h5py.File(NAME, "r") as f:
    try:
        list(f["d"].attrs)
    except (OSError, KeyError) as e:
        print(f"{h5py.version.hdf5_version}: refused: {e}")
    else:
        raise SystemExit("read")
print(f"generated {NAME}, continuation at {addr} of {length} bytes recorded as {length + 2**32}")

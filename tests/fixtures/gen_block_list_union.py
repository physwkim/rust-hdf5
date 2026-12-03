#!/usr/bin/env python3
"""Generate the fixtures of `tests/block_list_union.rs`.

  block_list_union_src.h5: "s", int32 10..20.
  block_list_union.h5 (libver earliest):
    "v": int32 (8,), a virtual dataset mapping elements 0..6 of "/s" in
      block_list_union_src.h5. libhdf5 stores its virtual selection, made as
      blocks [0..3] and [5..6], as a version-1 block list; the second block
      is then patched to [2..5], so the stored blocks overlap and their
      union is [0..5], and the mapping heap block's checksum is resealed.

H5S__hyper_deserialize ORs each stored block into the selection
(H5Shyper.c:4517-4524 at eeba6ab8), which counts only the elements not
selected yet (H5Shyper.c:9546), so the stored virtual selection holds the
6 elements its source does.

Run with h5py on libhdf5 2.0 first, then on 1.14.6 (whose files are kept):
  python3 gen_block_list_union.py  (from this dir)
"""
import h5py
import numpy as np

SRC = "block_list_union_src.h5"
NAME = "block_list_union.h5"
M = 0xFFFFFFFF


def rot(x, k):
    return ((x << k) | (x >> (32 - k))) & M


def lookup3(key):
    """Jenkins lookup3 hashlittle, H5_checksum_metadata."""
    n = len(key)
    a = b = c = (0xDEADBEEF + n) & M
    i = 0
    while n > 12:
        a = (a + int.from_bytes(key[i:i + 4], "little")) & M
        b = (b + int.from_bytes(key[i + 4:i + 8], "little")) & M
        c = (c + int.from_bytes(key[i + 8:i + 12], "little")) & M
        a = (a - c) & M; a ^= rot(c, 4); c = (c + b) & M
        b = (b - a) & M; b ^= rot(a, 6); a = (a + c) & M
        c = (c - b) & M; c ^= rot(b, 8); b = (b + a) & M
        a = (a - c) & M; a ^= rot(c, 16); c = (c + b) & M
        b = (b - a) & M; b ^= rot(a, 19); a = (a + c) & M
        c = (c - b) & M; c ^= rot(b, 4); b = (b + a) & M
        n -= 12
        i += 12
    if n == 0:
        return c
    tail = bytes(key[i:i + n]) + bytes(12 - n)
    a = (a + int.from_bytes(tail[0:4], "little")) & M
    b = (b + int.from_bytes(tail[4:8], "little")) & M
    c = (c + int.from_bytes(tail[8:12], "little")) & M
    c ^= b; c = (c - rot(b, 14)) & M
    a ^= c; a = (a - rot(c, 11)) & M
    b ^= a; b = (b - rot(a, 25)) & M
    c ^= b; c = (c - rot(b, 16)) & M
    a ^= c; a = (a - rot(c, 4)) & M
    b ^= a; b = (b - rot(a, 14)) & M
    c ^= b; c = (c - rot(b, 24)) & M
    return c


with h5py.File(SRC, "w") as f:
    f.create_dataset("s", data=np.arange(10, 20, dtype="<i4"))

vspace = h5py.h5s.create_simple((8,))
vspace.select_hyperslab((0,), (4,))
vspace.select_hyperslab((5,), (2,), op=h5py.h5s.SELECT_OR)
src = h5py.h5s.create_simple((10,))
src.select_hyperslab((0,), (6,))
dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
dcpl.set_virtual(vspace, SRC.encode(), b"/s", src)
with h5py.File(NAME, "w", libver="earliest") as f:
    h5py.h5d.create(f.id, b"v", h5py.h5t.STD_I32LE, h5py.h5s.create_simple((8,)), dcpl=dcpl)

buf = bytearray(open(NAME, "rb").read())
# The two stored blocks, as start/end pairs of 4-byte coordinates.
blocks = (0).to_bytes(4, "little") + (3).to_bytes(4, "little") \
    + (5).to_bytes(4, "little") + (6).to_bytes(4, "little")
at = bytes(buf).index(blocks)
assert bytes(buf).count(blocks) == 1
buf[at + 8:at + 16] = (2).to_bytes(4, "little") + (5).to_bytes(4, "little")
# The mapping heap block: version 0, entry count, entries, checksum.
coll = bytes(buf).rindex(b"GCOL", 0, at)
p = coll + 16
while not (p + 16 <= at < p + 16 + int.from_bytes(buf[p + 8:p + 16], "little")):
    p += 16 + (int.from_bytes(buf[p + 8:p + 16], "little") + 7) // 8 * 8
size = int.from_bytes(buf[p + 8:p + 16], "little")
block = p + 16
assert buf[block] == 0, buf[block]
buf[block + size - 4:block + size] = lookup3(bytes(buf[block:block + size - 4])).to_bytes(4, "little")
open(NAME, "wb").write(buf)

with h5py.File(NAME, "r") as f:
    print(h5py.version.hdf5_version, "v", f["v"][()].tolist())

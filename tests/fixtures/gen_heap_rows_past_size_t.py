#!/usr/bin/env python3
"""Generate `heap_rows_past_size_t.h5` for `tests/block_length_past_size_t.rs`.

A libver="latest" file whose group "g" keeps its 20 links in dense storage,
a fractal heap whose root is one direct block. The heap header then records
a table width of 2**15 and 65535 rows in the root, so the root reads as an
indirect block of 2**31 entries: more than 2**32 bytes, a length a 32-bit
`size_t` cannot hold. The header checksum is resealed.

libhdf5 2.0 refuses to list "g" ("addr overflow, addr = 1198, size =
4294705173, eoa = 1710"); libhdf5 1.14.6 crashes on it, so this script does
not read the file back.

Regenerate with:  python3 gen_heap_rows_past_size_t.py  (from this dir)
Requires h5py (libhdf5).
"""
import struct

import h5py

M = 0xFFFFFFFF


def rot(x, k):
    return ((x << k) | (x >> (32 - k))) & M


def lookup3(key):
    """Jenkins lookup3 hashlittle, the checksum of v2+ metadata blocks."""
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


NAME = "heap_rows_past_size_t.h5"
with h5py.File(NAME, "w", libver="latest") as f:
    g = f.create_group("g")
    for i in range(20):
        g[f"l{i:02}"] = h5py.SoftLink(f"/target{i:02}")
b = bytearray(open(NAME, "rb").read())
hits = [i for i in range(len(b) - 4) if b[i:i + 4] == b"FRHP"]
assert len(hits) == 1, hits
h = hits[0]
assert struct.unpack_from("<H", b, h + 7)[0] == 0, "unfiltered heap"
width, rows = struct.unpack_from("<H", b, h + 110)[0], struct.unpack_from("<H", b, h + 140)[0]
assert (width, rows) == (4, 0), (width, rows)
# Version-0 header, 8-byte sizes and addresses, no filters: the width at
# +110, the root's current rows at +140, the checksum over [h, h+142).
assert struct.unpack_from("<I", b, h + 142)[0] == lookup3(bytes(b[h:h + 142]))
struct.pack_into("<H", b, h + 110, 2**15)
struct.pack_into("<H", b, h + 140, 65535)
struct.pack_into("<I", b, h + 142, lookup3(bytes(b[h:h + 142])))
open(NAME, "wb").write(b)
print(f"generated {NAME}: heap header at {h}")

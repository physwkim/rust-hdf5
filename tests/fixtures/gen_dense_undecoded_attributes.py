#!/usr/bin/env python3
"""Generate the fixture of `tests/dense_undecoded_attributes.rs`: dense
attribute sets holding one attribute libhdf5 cannot decode.

  dense_undecoded_attributes.h5 (libver latest):
    "u"  int32[4]; attributes "good" (7), "a0".."a9" (0..9), "zq_bad" (1)
    "t"  a group tracking and indexing attribute creation order;
         attributes "t0".."t9" (0..9), "zq_tbad" (1)
    "s"  int32[2], a dimension scale named "x"; attributes CLASS, NAME,
         "c0".."c2" (0..2), "zq_sbad" (1): six, still dense after three
         deletes, so one more delete takes the set below min_dense
  Each "zq_" attribute's message version, in its fractal heap direct
  block, is patched to 9 and the block resealed.

Regenerate with:  python3 gen_dense_undecoded_attributes.py  (from this dir)
Requires h5py (libhdf5).
"""
import struct

import h5py
import numpy as np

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


def reseal_direct_block(b, at):
    """Reseal the fractal heap direct block holding byte `at`: its checksum
    follows the block offset, whose width and the block size are found as
    the pair whose checksum matches the stored one."""
    start = bytes(b).rfind(b"FHDB", 0, at)
    for width in range(1, 9):
        ck = start + 4 + 1 + 8 + width
        stored = struct.unpack("<I", bytes(b[ck:ck + 4]))[0]
        for size in [1 << k for k in range(6, 17)]:
            if start + size < at:
                continue
            blk = bytearray(b[start:start + size])
            blk[ck - start:ck - start + 4] = bytes(4)
            if lookup3(bytes(blk)) == stored:
                return lambda: reseal(b, start, ck, size)
    raise AssertionError("no direct block checksum matches")


def reseal(b, start, ck, size):
    blk = bytearray(b[start:start + size])
    blk[ck - start:ck - start + 4] = bytes(4)
    b[ck:ck + 4] = struct.pack("<I", lookup3(bytes(blk)))


OUT = "dense_undecoded_attributes.h5"
with h5py.File(OUT, "w", libver="latest") as f:
    u = f.create_dataset("u", data=np.arange(4, dtype="<i4"))
    u.attrs["good"] = np.int32(7)
    for i in range(10):
        u.attrs[f"a{i}"] = np.int32(i)
    u.attrs["zq_bad"] = np.int32(1)
    t = f.create_group("t", track_order=True)
    for i in range(10):
        t.attrs[f"t{i}"] = np.int32(i)
    t.attrs["zq_tbad"] = np.int32(1)
    s = f.create_dataset("s", data=np.arange(2, dtype="<i4"))
    h5py.h5ds.set_scale(s.id, b"x")
    for i in range(6):
        s.attrs[f"c{i}"] = np.int32(i)
    s.attrs["zq_sbad"] = np.int32(1)
    for i in range(3, 6):
        del s.attrs[f"c{i}"]
b = bytearray(open(OUT, "rb").read())
for name in [b"zq_bad\0", b"zq_tbad\0", b"zq_sbad\0"]:
    # The version byte of a version-3 attribute message, 9 bytes ahead of
    # its name.
    at = bytes(b).index(name) - 9
    assert b[at] == 3, b[at]
    sealed = reseal_direct_block(b, at)
    b[at] = 9
    sealed()
open(OUT, "wb").write(b)

#!/usr/bin/env python3
"""Generate the fixture of `tests/unread_attribute_sets.rs`'s handle writes:
objects whose attribute set holds one attribute libhdf5 cannot decode, every
object of the file one libhdf5's tools load.

  unread_attribute_writes.h5 (libver latest):
    "in_kept"   a group with attribute "g" (3), then "zq_gbad" (1)
    "attr_bad"  int32[4] with attribute "good" (1), then "zq_bad" (1)
  Each "zq_" attribute's message version is patched to 9, its chunk
  resealed.

Regenerate with:  python3 gen_unread_attribute_writes.py  (from this dir)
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


def patch(b, at, new, sig):
    """Overwrite b[at:] with `new`, then reseal the checksummed block with
    signature `sig` that holds it (None for an unchecksummed v1 node; OHDR
    for any chunk of a version-2 object header, OHDR or OCHK)."""
    if sig is None:
        b[at:at + len(new)] = new
        return
    sigs = [b"OHDR", b"OCHK"] if sig == b"OHDR" else [sig]
    start = max(bytes(b).rfind(s, 0, at) for s in sigs)
    end = next(e for e in range(at + len(new), start + 65536)
               if struct.unpack("<I", bytes(b[e:e + 4]))[0] == lookup3(bytes(b[start:e])))
    b[at:at + len(new)] = new
    b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[start:end])))

OUT = "unread_attribute_writes.h5"
with h5py.File(OUT, "w", libver="latest") as f:
    g = f.create_group("in_kept")
    g.attrs["g"] = np.int32(3)
    g.attrs["zq_gbad"] = np.int32(1)
    d = f.create_dataset("attr_bad", data=np.arange(4, dtype="<i4"))
    d.attrs["good"] = np.int32(1)
    d.attrs["zq_bad"] = np.int32(1)
b = bytearray(open(OUT, "rb").read())
for name in [b"zq_gbad\0", b"zq_bad\0"]:
    # The version byte of a version-3 attribute message, 9 bytes ahead of
    # its name.
    at = bytes(b).index(name) - 9
    assert b[at] == 3, b[at]
    patch(b, at, b"\x09", b"OHDR")
open(OUT, "wb").write(b)

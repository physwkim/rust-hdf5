#!/usr/bin/env python3
"""Generate the fixtures of `tests/attribute_extent_count.rs`: attributes
whose extent holds no elements, beside attributes that do.

  attribute_extent_count_v1.h5 : version-1 headers (libver earliest).
  attribute_extent_count_v2.h5 : version-2 headers (libver latest), each
                                 patched block resealed.
    "/"  attributes "n" (h5py.Empty int32, a NULL extent) and "z" (int32 3).
    "d"  int32 scalar 5, attributes "n" (h5py.Empty float64) and "z" (int32 3).
    "w"  int32[4], attributes "wrapped" and "good" (int32 7). "wrapped" is
         written as int32[1, 1] = 9, then its current and maximum dimensions
         are patched to 2**32 x 2**32, whose product wraps to 0 in 64 bits.

Regenerate with:  python3 gen_attribute_extent_count.py  (from this dir)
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


def patch(b, at, new, sealed):
    """Overwrite b[at:] with `new`; when `sealed`, reseal the OHDR or OCHK
    chunk that holds it."""
    if sealed:
        start = max(b.rfind(b"OHDR", 0, at), b.rfind(b"OCHK", 0, at))
        end = next(e for e in range(at + len(new), start + 65536)
                   if struct.unpack_from("<I", b, e)[0] == lookup3(bytes(b[start:e])))
    b[at:at + len(new)] = new
    if sealed:
        struct.pack_into("<I", b, end, lookup3(bytes(b[start:end])))


def wrap(b, msg_version):
    """Give the "wrapped" attribute 2**32 x 2**32 current and maximum
    dimensions."""
    name = b.find(b"wrapped\x00")
    assert name > 0
    v = name - (9 if msg_version >= 3 else 8)
    assert b[v] == msg_version
    nsz, dts = struct.unpack_from("<HH", b, v + 2)
    assert nsz == 8
    if msg_version >= 3:
        ds = name + nsz + dts
        assert bytes(b[ds:ds + 4]) == bytes([2, 2, 1, 1]), bytes(b[ds:ds + 4])
        dims = ds + 4
    else:
        ds = name + 8 + (dts + 7) // 8 * 8
        assert bytes(b[ds:ds + 3]) == bytes([1, 2, 1]), bytes(b[ds:ds + 3])
        dims = ds + 8
    assert struct.unpack_from("<4Q", b, dims) == (1, 1, 1, 1)
    patch(b, dims, struct.pack("<4Q", *[1 << 32] * 4), msg_version >= 3)


for libver, out, msg_version in [("earliest", "attribute_extent_count_v1.h5", 1),
                                 ("latest", "attribute_extent_count_v2.h5", 3)]:
    with h5py.File(out, "w", libver=libver) as f:
        f.attrs["n"] = h5py.Empty("<i4")
        f.attrs["z"] = np.int32(3)
        d = f.create_dataset("d", data=np.int32(5))
        d.attrs["n"] = h5py.Empty("<f8")
        d.attrs["z"] = np.int32(3)
        w = f.create_dataset("w", data=np.arange(4, dtype="<i4"))
        w.attrs["wrapped"] = np.array([[9]], "<i4")
        w.attrs["good"] = np.int32(7)
    b = bytearray(open(out, "rb").read())
    wrap(b, msg_version)
    open(out, "wb").write(b)

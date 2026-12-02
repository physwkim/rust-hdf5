#!/usr/bin/env python3
"""Generate the fixture of `tests/dataspace_unknown_class.rs`: version-2
dataspace messages whose class byte names no class libhdf5 knows.

  dataspace_unknown_class.h5 (libver latest, each patched block resealed):
    "space_unknown"  int32 scalar 5, its dataspace class byte set to 3.
    "space_known"    int32 scalar 6.
    "/" attributes   "attr_unknown" (int32 scalar 1, class byte set to 255)
                     and "attr_after" (int32 scalar 3).
    "space_ranked"   int32[4], attributes "attr_ranked" (int32[2], class
                     byte set to 3 at rank 1) and "attr_good" (int32 7).

Regenerate with:  python3 gen_dataspace_unknown_class.py  (from this dir)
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


def messages(b, oh):
    """(type, body offset) of each message of the v2 header at `oh`,
    continuation chunks included."""
    assert b[oh:oh + 4] == b"OHDR"
    fl = b[oh + 5]
    p = oh + 6 + (16 if fl & 0x20 else 0) + (4 if fl & 0x10 else 0)
    w = 1 << (fl & 3)
    chunks = [(p + w, p + w + int.from_bytes(b[p:p + w], "little"))]
    while chunks:
        p, end = chunks.pop(0)
        while p + 4 <= end:
            t = b[p]
            size = int.from_bytes(b[p + 1:p + 3], "little")
            p += 4 + (2 if fl & 0x04 else 0)
            if t == 0x10:
                at, length = struct.unpack_from("<QQ", b, p)
                assert b[at:at + 4] == b"OCHK"
                chunks.append((at + 4, at + length - 4))
            yield t, p
            p += size


def set_class(b, ds, rank, byte):
    assert bytes(b[ds:ds + 2]) == bytes([2, rank]) and b[ds + 3] in (0, 1), bytes(b[ds:ds + 4])
    patch(b, ds + 3, bytes([byte]), True)


def attr_space(b, name):
    at = b.find(name + b"\x00")
    assert at > 0 and b.find(name + b"\x00", at + 1) < 0
    v = at - 9
    assert b[v] == 3
    nsz, dts = struct.unpack_from("<HH", b, v + 2)
    return at + nsz + dts


OUT = "dataspace_unknown_class.h5"
with h5py.File(OUT, "w", libver="latest") as f:
    f.create_dataset("space_unknown", data=np.int32(5))
    f.create_dataset("space_known", data=np.int32(6))
    f.attrs["attr_unknown"] = np.int32(1)
    f.attrs["attr_after"] = np.int32(3)
    r = f.create_dataset("space_ranked", data=np.arange(4, dtype="<i4"))
    r.attrs["attr_ranked"] = np.array([1, 2], "<i4")
    r.attrs["attr_good"] = np.int32(7)
    unknown = h5py.h5o.get_info(f["space_unknown"].id).addr
b = bytearray(open(OUT, "rb").read())
ds = next(p for t, p in messages(b, unknown) if t == 0x01)
set_class(b, ds, 0, 3)
set_class(b, attr_space(b, b"attr_unknown"), 0, 255)
set_class(b, attr_space(b, b"attr_ranked"), 1, 3)
open(OUT, "wb").write(b)

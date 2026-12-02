#!/usr/bin/env python3
"""Generate the fixtures of `tests/continuation_order.rs`: a dataset "d",
int32[4], whose chunk 0 holds two continuation messages, the first leading to
the chunk that holds attribute "big0", the second to the chunk that holds
"late"; one of the two has its message version patched to 9, which libhdf5
refuses to decode.

  continuation_order_v1_<which>.h5 : version-1 header (libver earliest).
  continuation_order_v2_<which>.h5 : version-2 header (libver latest), the
                                     patched chunk resealed. A dataset "e"
                                     made right after "d" keeps chunk 0 from
                                     growing in place.
    <which> "first_bad"   "big0" patched.
            "second_bad"  "late" patched.

Prints the chunks of "d" and the attributes in each.

Regenerate with:  python3 gen_continuation_order.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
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


def chunks(b, addr):
    """(start, length, area start, area end) of chunk 0 and the chunks its
    continuation messages lead to, in the order those messages stand, and
    whether the header is version 2."""
    v2 = b[addr:addr + 4] == b"OHDR"
    if v2:
        fl = b[addr + 5]
        assert not fl & 0x04
        p = addr + 6 + (16 if fl & 0x20 else 0) + (4 if fl & 0x10 else 0)
        w = 1 << (fl & 3)
        size = int.from_bytes(b[p:p + w], "little")
        first = (addr, p + w + size + 4 - addr, p + w, p + w + size)
    else:
        size = struct.unpack_from("<I", b, addr + 8)[0]
        first = (addr, 16 + size, addr + 16, addr + 16 + size)
    out = [first]
    for at, t, _ in messages(b, first, v2):
        if t == 0x10:
            ca, cl = struct.unpack_from("<QQ", b, at + (4 if v2 else 8))
            out.append((ca, cl, ca + 4, ca + cl - 4) if v2 else (ca, cl, ca, ca + cl))
    return out, v2


def messages(b, chunk, v2):
    env = 4 if v2 else 8
    p, out = chunk[2], []
    while p + env <= chunk[3]:
        if v2:
            t, size = b[p], struct.unpack_from("<H", b, p + 1)[0]
        else:
            t, size = struct.unpack_from("<HH", b, p)
        out.append((p, t, size))
        p += env + size
    return out


def attr_name(b, body):
    """Name of the attribute message whose body starts at `body`, and where
    its version byte is."""
    nlen = struct.unpack_from("<H", b, body + 2)[0]
    at = body + (9 if b[body] >= 3 else 8)
    return b[at:at + nlen - 1].decode(), body


BAD = {"first_bad": (1, "big0"), "second_bad": (2, "late")}

for libver, stem, neighbour in [("earliest", "continuation_order_v1", False),
                                ("latest", "continuation_order_v2", True)]:
    base = f"{stem}_base.h5"
    with h5py.File(base, "w", libver=libver) as f:
        d = f.create_dataset("d", data=np.arange(4, dtype="<i4"))
        if neighbour:
            f.create_dataset("e", data=np.arange(4, dtype="<i4"))
        d.attrs["small"] = np.int32(1)
        for i in range(3):
            d.attrs[f"big{i}"] = np.arange(40, dtype="<f8")
        del d.attrs["small"]
        d.attrs["late"] = np.arange(60, dtype="<f8")
    with h5py.File(base, "r") as f:
        addr = h5py.h5g.get_objinfo(f.id, b"d").objno[0]
    clean = open(base, "rb").read()
    os.remove(base)
    cs, v2 = chunks(clean, addr)
    env = 4 if v2 else 8
    held = [[attr_name(clean, at + env) for at, t, _ in messages(clean, c, v2) if t == 0x0C]
            for c in cs]
    names = [[n for n, _ in h] for h in held]
    print(stem, [(c[0], n) for c, n in zip(cs, names)])
    assert len(cs) == 3 and not names[0], names
    assert "big0" in names[1] and "late" in names[2], names
    for which, (chunk, bad) in BAD.items():
        b = bytearray(clean)
        b[dict(held[chunk])[bad]] = 9
        if v2:
            start, length = cs[chunk][0], cs[chunk][1]
            b[start + length - 4:start + length] = struct.pack(
                "<I", lookup3(bytes(b[start:start + length - 4])))
        open(f"{stem}_{which}.h5", "wb").write(b)

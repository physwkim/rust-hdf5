#!/usr/bin/env python3
"""Generate the fixtures of the kept-header shared-message test in
`tests/kept_attr_writes.rs`: objects a write session's reopen keeps by their
bytes whose datatype message is a pointer to a committed datatype, "t".

  kept_shared_attr.h5 (libver latest):
    t      committed int32
    ea     int32 0..7 of type t, chunked under an extensible array whose
           index block fails its checksum, so the reopen keeps it
    k      a group whose attribute "zq_bad" has version 9, so the reopen
           keeps it, holding
    k/d    int32 0..2 of type t
  kept_shared_attr_v1.h5 (libver earliest): t, k and k/d as above.

Regenerate with:  python3 gen_kept_shared_attr.py  (from this dir)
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


def break_attribute(b, addr, name):
    """Give the attribute message named `name` version 9: in the first chunk
    of the version-2 header at `addr`, or in any chunk of the version-1 one."""
    if b[addr:addr + 4] == b"OHDR":
        fl = b[addr + 5]
        p = addr + 6 + (16 if fl & 0x20 else 0) + (4 if fl & 0x10 else 0)
        w = 1 << (fl & 3)
        size = int.from_bytes(b[p:p + w], "little")
        p, end, env = p + w, p + w + size, 4 + (2 if fl & 0x04 else 0)
        while p + env <= end:
            t, n = b[p], struct.unpack_from("<H", b, p + 1)[0]
            if t == 0x0C and name in bytes(b[p + env:p + env + n]):
                b[p + env] = 9
                b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[addr:end])))
                return
            p += env + n
        raise AssertionError((addr, name))
    chunks = [(addr + 16, struct.unpack_from("<I", b, addr + 8)[0])]
    while chunks:
        p, size = chunks.pop()
        end = p + size
        while p + 8 <= end:
            t, n = struct.unpack_from("<HH", b, p)
            if t == 0x10:
                chunks.append(struct.unpack_from("<QQ", b, p + 8))
            if t == 0x0C and name in bytes(b[p + 8:p + 8 + n]):
                b[p + 8] = 9
                return
            p += 8 + n
    raise AssertionError((addr, name))


def make(out, libver):
    with h5py.File(out, "w", libver=libver) as f:
        f["t"] = np.dtype("<i4")
        t = f["t"]
        if libver == "latest":
            f.create_dataset("ea", data=np.arange(8, dtype="<i4"), dtype=t,
                             maxshape=(None,), chunks=(2,))
        k = f.create_group("k")
        k.create_dataset("d", data=np.arange(3, dtype="<i4"), dtype=t)
        k.attrs["zq_bad"] = np.int32(1)
        kaddr = h5py.h5o.get_info(k.id).addr
    b = bytearray(open(out, "rb").read())
    break_attribute(b, kaddr, b"zq_bad\0")
    if libver == "latest":
        at = [i for i in range(len(b) - 4) if b[i:i + 4] == b"EAIB"]
        assert len(at) == 1, at
        b[at[0] + 6] ^= 0xFF
    open(out, "wb").write(b)


make("kept_shared_attr.h5", "latest")
make("kept_shared_attr_v1.h5", "earliest")

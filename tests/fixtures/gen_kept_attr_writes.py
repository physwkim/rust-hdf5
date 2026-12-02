#!/usr/bin/env python3
"""Generate the fixture of `tests/kept_attr_writes.rs`: objects inside a group
a write session's reopen keeps by its bytes, one per way a new attribute
reaches an object header.

  kept_attr_writes.h5 (libver latest), datasets int32 0..3:
    k        a group with attributes "g" (3) and "zq_bad", which has
             version 9, so the reopen keeps it and all it holds
    k/room   attribute "a" (1); chunk 0 has room for another
    k/full   attributes "a" (1) and "f" (int8[84]), which fill chunk 0
    k/eight  attributes a0..a7 (0..7): compact, at max_compact
    k/dense  attributes a0..a9 (0..9): dense
    k/sub    a group with attribute "a" (5), holding "x"
  kept_attr_writes_v1.h5 (libver earliest): the same "k", holding
    k/d      int32 0..3, attribute "a" (1), tracking times

Regenerate with:  python3 gen_kept_attr_writes.py  (from this dir)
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


def chunk0(b, addr):
    """(messages as (at, type, size), area end, chunk end) of chunk 0 of the
    version-2 object header at `addr`."""
    assert b[addr:addr + 4] == b"OHDR"
    fl = b[addr + 5]
    assert not fl & 0x04
    p = addr + 6 + (16 if fl & 0x20 else 0) + (4 if fl & 0x10 else 0)
    w = 1 << (fl & 3)
    end = p + w + int.from_bytes(b[p:p + w], "little")
    p += w
    out = []
    while p + 4 <= end:
        t, size = b[p], struct.unpack_from("<H", b, p + 1)[0]
        out.append((p, t, size))
        p += 4 + size
    return out, end


OUT = "kept_attr_writes.h5"
with h5py.File(OUT, "w", libver="latest") as f:
    k = f.create_group("k")
    k.attrs["g"] = np.int32(3)
    k.attrs["zq_bad"] = np.int32(1)
    for name in ["room", "full", "eight", "dense"]:
        k.create_dataset(name, data=np.arange(4, dtype="<i4"))
    k["room"].attrs["a"] = np.int32(1)
    k["full"].attrs["a"] = np.int32(1)
    # Chunk 0 ends where the file did, so libhdf5 grew it to take this.
    k["full"].attrs["f"] = np.zeros(84, dtype="i1")
    for i in range(8):
        k["eight"].attrs[f"a{i}"] = np.int32(i)
    for i in range(10):
        k["dense"].attrs[f"a{i}"] = np.int32(i)
    sub = k.create_group("sub")
    sub.attrs["a"] = np.int32(5)
    sub.create_dataset("x", data=np.arange(3, dtype="<i4"))
    addrs = {n: h5py.h5o.get_info(f[n].id).addr for n in ["k", "k/full"]}
    assert h5py.h5o.get_info(f["k/dense"].id).meta_size.attr.index_size > 0
    assert h5py.h5o.get_info(f["k/eight"].id).meta_size.attr.index_size == 0
b = bytearray(open(OUT, "rb").read())
msgs, end = chunk0(b, addrs["k/full"])
assert not [m for m in msgs if m[1] in (0x00, 0x10)], msgs
msgs, end = chunk0(b, addrs["k"])
at = [at for at, t, size in msgs if t == 0x0C and b"zq_bad\0" in bytes(b[at + 4:at + 4 + size])]
assert len(at) == 1, at
b[at[0] + 4] = 9
b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[addrs["k"]:end])))
open(OUT, "wb").write(b)

V1 = "kept_attr_writes_v1.h5"
with h5py.File(V1, "w", libver="earliest") as f:
    k = f.create_group("k")
    k.attrs["g"] = np.int32(3)
    k.attrs["zq_bad"] = np.int32(1)
    k.create_dataset("d", data=np.arange(4, dtype="<i4"), track_times=True)
    k["d"].attrs["a"] = np.int32(1)
    kaddr = h5py.h5o.get_info(f["k"].id).addr
b = bytearray(open(V1, "rb").read())
assert b[kaddr] == 1
todo, hits = [(kaddr + 16, struct.unpack_from("<I", b, kaddr + 8)[0])], []
while todo:
    p, size = todo.pop()
    end = p + size
    while p + 8 <= end:
        t, size = struct.unpack_from("<HH", b, p)
        if t == 0x10:
            todo.append(struct.unpack_from("<QQ", b, p + 8))
        if t == 0x0C and b"zq_bad\0" in bytes(b[p + 8:p + 8 + size]):
            hits.append(p + 8)
        p += 8 + size
assert len(hits) == 1, hits
b[hits[0]] = 9
open(V1, "wb").write(b)

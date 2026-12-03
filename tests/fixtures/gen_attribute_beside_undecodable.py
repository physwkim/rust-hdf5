#!/usr/bin/env python3
"""Generate the fixtures of `tests/attribute_beside_undecodable.rs`: int32[4]
datasets carrying an attribute "attr_bad" whose message version is patched to
9, which libhdf5 refuses to decode, beside int32 attributes that decode.

  attribute_beside_undecodable_v1.h5 : version-1 headers (libver earliest).
  attribute_beside_undecodable_v2.h5 : version-2 headers (libver latest), each
                                       patched block resealed.
    "bad_first"  compact: "attr_bad" then "good" in header order.
    "bad_last"   compact: "good" then "attr_bad".
    "dense"      (v2 only) dense: "attr_bad", "a0".."a8", "good".

Regenerate with:  python3 gen_attribute_beside_undecodable.py  (from this dir)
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


def chunk0_end(b, addr):
    """End of chunk 0's messages of the header at `addr`; for v2, where its
    checksum starts."""
    if b[addr:addr + 4] != b"OHDR":
        return addr + 16 + struct.unpack_from("<I", b, addr + 8)[0]
    fl = b[addr + 5]
    p = addr + 6 + (16 if fl & 0x20 else 0) + (4 if fl & 0x10 else 0)
    w = 1 << (fl & 3)
    return p + w + int.from_bytes(b[p:p + w], "little")


def reseal_fhdb(b, at):
    """Reseal the fractal heap direct block holding byte `at`: its checksum
    sits after the block offset and covers the whole block with itself
    zeroed. Block size and offset width are those the stored checksum
    verifies under."""
    blk = b.rfind(b"FHDB", 0, at)
    found = []
    for off_size in range(1, 9):
        cs = blk + 4 + 1 + 8 + off_size
        for size in (256 << k for k in range(12)):
            if blk + size > len(b) or at >= blk + size:
                continue
            img = bytearray(b[blk:blk + size])
            stored = struct.unpack_from("<I", img, cs - blk)[0]
            img[cs - blk:cs - blk + 4] = bytes(4)
            if lookup3(bytes(img)) == stored:
                found.append((cs, size))
    assert len(found) == 1, found
    cs, size = found[0]
    return blk, cs, size


def poison(b, addr, msg_version, dense):
    """Set the version of the "attr_bad" attribute message to 9."""
    name = b.find(b"attr_bad\x00", addr)
    assert name > 0
    v = name - (9 if msg_version >= 3 else 8)
    assert (b[v], struct.unpack_from("<H", b, v + 2)[0]) == (msg_version, 9)
    if dense:
        blk, cs, size = reseal_fhdb(b, v)
        b[v] = 9
        img = bytearray(b[blk:blk + size])
        img[cs - blk:cs - blk + 4] = bytes(4)
        struct.pack_into("<I", b, cs, lookup3(bytes(img)))
    else:
        end = chunk0_end(b, addr)
        assert v < end
        b[v] = 9
        if msg_version >= 3:
            b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[addr:end])))


ORDERS = {
    "bad_first": ["attr_bad", "good"],
    "bad_last": ["good", "attr_bad"],
    "dense": ["attr_bad"] + [f"a{i}" for i in range(9)] + ["good"],
}

for libver, out, names, msg_version in [
        ("earliest", "attribute_beside_undecodable_v1.h5", ["bad_first", "bad_last"], 1),
        ("latest", "attribute_beside_undecodable_v2.h5",
         ["bad_first", "bad_last", "dense"], 3)]:
    with h5py.File(out, "w", libver=libver) as f:
        for n in names:
            d = f.create_dataset(n, data=np.arange(4, dtype="<i4"))
            for a in ORDERS[n]:
                d.attrs[a] = np.int32(7)
            dense = h5py.h5o.get_info(d.id).meta_size.attr.index_size > 0
            assert dense == (n == "dense"), (out, n)
    with h5py.File(out, "r") as f:
        addrs = {n: h5py.h5g.get_objinfo(f.id, n.encode()).objno[0] for n in names}
    b = bytearray(open(out, "rb").read())
    for n in names:
        poison(b, addrs[n], msg_version, n == "dense")
    open(out, "wb").write(b)

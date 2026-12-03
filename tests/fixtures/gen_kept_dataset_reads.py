#!/usr/bin/env python3
"""Generate the fixtures of `tests/kept_dataset_reads.rs`: datasets a write
session's reopen keeps by their bytes, one per reason it keeps one.

  kept_dataset_reads.h5 (libver latest), int32 0..n unless noted:
    attr_bad, attr_bad_alias : one dataset, two hard links; its attributes
                               "good" (7) and "r" come before "zq_bad",
                               which has version 9
    in_kept, in_kept2        : one group, two hard links; its attribute "g"
                               (3) comes before "zq_gbad", which has version
                               9; it holds "d" (int32 0..3), "alias" (a hard
                               link to "plain"), "soft" (-> /plain), "kid" (a
                               hard link to the group "kid", attribute
                               "k" = 1), "t" (a committed int16) and "sub" (a
                               group with attribute "a" = 5 holding "x",
                               int32 0..2)
    vds_kept                 : virtual, over "plain", with an attribute
                               "zq_vbad" of version 9
    refs                     : object references to attr_bad, in_kept/d and
                               plain
    unknown_w                : its attribute message retyped 0x1f, unknown,
                               flagged fail-if-unknown-and-open-for-write
    nlink_bad, nlink_bad2    : one dataset, two hard links; its link count
                               message has version 9
    ea_bad                   : chunked under an extensible array whose index
                               block checksum no longer matches
    vds_bad                  : virtual, over "plain", with its mapping list's
                               global heap entry count corrupted
    time                     : float32 whose datatype message is retyped as a
                               32-bit time type
    hdr_bad                  : object header version 9
    plain                    : untouched but for an attribute "rk", an object
                               reference to vds_kept, as attr_bad's "r" is
  kept_dataset_reads_v1.h5 (libver earliest):
    mtime_bad                : modification time message has version 9
    plain                    : untouched

Regenerate with:  python3 gen_kept_dataset_reads.py  (from this dir)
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

LATEST = "kept_dataset_reads.h5"
V1 = "kept_dataset_reads_v1.h5"


def header_addr(path, name):
    with h5py.File(path, "r") as f:
        return h5py.h5o.get_info(f[name].id).addr


def v2_messages(b, addr):
    """(type, body offset, body size) of each message of the version-2
    object header at `addr`, chunk 0 first, then each continuation chunk."""
    assert b[addr:addr + 4] == b"OHDR" and b[addr + 4] == 2
    flags = b[addr + 5]
    p = addr + 6 + (16 if flags & 0x20 else 0) + (4 if flags & 0x10 else 0)
    n = 1 << (flags & 3)
    chunks = [(p + n, p + n + int.from_bytes(b[p:p + n], "little"))]
    out = []
    while chunks:
        p, end = chunks.pop(0)
        while p + 4 <= end:
            t, size = b[p], int.from_bytes(b[p + 1:p + 3], "little")
            p += 4 + (2 if flags & 0x04 else 0)
            out.append((t, p, size))
            if t == 0x10:
                ca, cl = struct.unpack_from("<QQ", b, p)
                chunks.append((ca + 4, ca + cl - 4))
            p += size
    return out


def v1_messages(b, addr):
    """The same for the version-1 object header at `addr`."""
    assert b[addr] == 1
    nmesgs = int.from_bytes(b[addr + 2:addr + 4], "little")
    size = int.from_bytes(b[addr + 8:addr + 12], "little")
    p, end, out = addr + 16, addr + 16 + size, []
    while p + 8 <= end and len(out) < nmesgs:
        t, msize = int.from_bytes(b[p:p + 2], "little"), int.from_bytes(b[p + 2:p + 4], "little")
        out.append((t, p + 8, msize))
        p += 8 + msize
    return out


def only(hits):
    assert len(hits) == 1, hits
    return hits[0]


def attribute_named(b, msgs, name):
    """The body offset of the attribute message (0x0c) named `name`."""
    return only([at for t, at, size in msgs if t == 0x0C and name in bytes(b[at:at + size])])


with h5py.File(LATEST, "w", libver="latest") as f:
    f["plain"] = np.arange(4, dtype="<i4")
    f["attr_bad"] = np.arange(4, dtype="<i4")
    f["attr_bad"].attrs["good"] = np.int32(7)
    f["attr_bad"].attrs["r"] = f["plain"].ref
    f["attr_bad"].attrs["zq_bad"] = np.int32(1)
    f["attr_bad_alias"] = f["attr_bad"]
    g = f.create_group("in_kept")
    g.attrs["g"] = np.int32(3)
    g.attrs["zq_gbad"] = np.int32(1)
    g["d"] = np.arange(3, dtype="<i4")
    g["alias"] = f["plain"]
    g["soft"] = h5py.SoftLink("/plain")
    f.create_group("kid").attrs["k"] = np.int32(1)
    g["kid"] = f["kid"]
    g["t"] = np.dtype("<i2")
    sub = g.create_group("sub")
    sub.attrs["a"] = np.int32(5)
    sub["x"] = np.arange(2, dtype="<i4")
    f["in_kept2"] = g
    f["nlink_bad"] = np.arange(5, dtype="<i4")
    f["nlink_bad2"] = f["nlink_bad"]
    f.create_dataset("ea_bad", data=np.arange(8, dtype="<i4"), maxshape=(None,), chunks=(2,))
    lay = h5py.VirtualLayout(shape=(4,), dtype="<i4")
    lay[:] = h5py.VirtualSource(".", "plain", shape=(4,))
    f.create_virtual_dataset("vds_bad", lay, fillvalue=-1)
    f.create_virtual_dataset("vds_kept", lay, fillvalue=-1).attrs["zq_vbad"] = np.int32(1)
    f["time"] = np.arange(4, dtype="<f4")
    f["hdr_bad"] = np.arange(2, dtype="<i4")
    f.create_dataset("refs", data=[f["attr_bad"].ref, f["in_kept/d"].ref, f["plain"].ref],
                     dtype=h5py.ref_dtype)
    f["plain"].attrs["rk"] = f["vds_kept"].ref
    f["attr_bad"].attrs.modify("r", f["vds_kept"].ref)
    f["unknown_w"] = np.arange(4, dtype="<i4")
    f["unknown_w"].attrs["zq_u"] = np.int32(1)

addr = {n: header_addr(LATEST, n)
        for n in ["attr_bad", "in_kept", "vds_kept", "unknown_w", "nlink_bad", "time", "hdr_bad"]}
b = bytearray(open(LATEST, "rb").read())

for obj, name in [("attr_bad", b"zq_bad\0"), ("in_kept", b"zq_gbad\0"),
                  ("vds_kept", b"zq_vbad\0")]:
    at = attribute_named(b, v2_messages(b, addr[obj]), name)
    assert b[at] == 3, b[at]
    patch(b, at, b"\x09", b"OHDR")

# The message header before the body: type, size (2), flags.
at = attribute_named(b, v2_messages(b, addr["unknown_w"]), b"zq_u\0") - 4
assert b[at] == 0x0C, b[at]
patch(b, at, bytes([0x1F]) + b[at + 1:at + 3] + bytes([b[at + 3] | 0x08]), b"OHDR")

at = only([at for t, at, _ in v2_messages(b, addr["nlink_bad"]) if t == 0x16])
assert b[at] == 0 and int.from_bytes(b[at + 1:at + 5], "little") == 2
patch(b, at, b"\x09", b"OHDR")

# Version 1, class 1 (float), 4 bytes: rewritten as a version-1 time type of
# 32 bits (H5Odtype.c:280-282), the float's other property bytes left unread.
at = only([at for t, at, _ in v2_messages(b, addr["time"]) if t == 0x03])
assert b[at] == 0x11 and int.from_bytes(b[at + 4:at + 8], "little") == 4
patch(b, at, bytes([0x12, 0, 0, 0]) + b[at + 4:at + 8] + bytes([32, 0]), b"OHDR")

b[addr["hdr_bad"] + 4] = 9

# Unresealed on purpose: a checksum that does not match is what makes each
# block not read back. EAIB: a byte past its signature; GCOL: the top byte of
# the entry count of the collection's first object, vds_bad's mapping list,
# past the 32 bytes of collection and object header.
for sig, off in [(b"EAIB", 6), (b"GCOL", 40)]:
    at = only([i for i in range(len(b) - 4) if b[i:i + 4] == sig])
    b[at + off] ^= 0xFF
open(LATEST, "wb").write(b)

with h5py.File(V1, "w", libver="earliest") as f:
    f["plain"] = np.arange(4, dtype="<i4")
    f.create_dataset("mtime_bad", data=np.arange(6, dtype="<i4"), track_times=True)
b = bytearray(open(V1, "rb").read())
at = only([at for t, at, _ in v1_messages(b, header_addr(V1, "mtime_bad")) if t == 0x12])
assert b[at] == 1, b[at]
b[at] = 9
open(V1, "wb").write(b)

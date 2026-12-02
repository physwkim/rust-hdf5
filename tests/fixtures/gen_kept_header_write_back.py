#!/usr/bin/env python3
"""Generate the fixtures of `tests/kept_header_write_back.rs`: objects a write
session's reopen keeps by their bytes whose headers loading with the file
open for writing changes, and the same files after libhdf5 opened them
read-write and closed.

  kept_header_write_back_v1.h5 : version-1 headers (libver earliest).
  kept_header_write_back_v2.h5 : version-2 headers (libver latest), each
                                 patched chunk resealed.
    "ks"        int32[4] with an attribute "zq_bad" of version 9, which keeps
                it, and a null message split in two.
    "kg"        a group kept the same way ("zq_gbad"), its null split.
    "kg/d"      int32[4], its null split; kept by being inside "kg".
    "kg2"       as "kg", with an attribute "pad2" after "zq_gbad" and "e" in
                place of "d"; the session opens the group and lists it.
    "kg2/e"     int32[4], its null split; loaded by that listing.
    "untouched" as "ks"; the session below does not open it.
  *_libhdf5.h5 : each file after h5py opened "ks", "kg/d" and "kg2"
                 read-write, listed "kg2" by kind, and closed it.
  *_libhdf5_visit.h5 : each file after h5py visited every object of it
                 read-write (H5Ovisit) and closed it.

Prints, per file, the blocks of every object header, for the test's tables.

Regenerate with:  python3 gen_kept_header_write_back.py  (from this dir)
Requires h5py (libhdf5).
"""
import shutil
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
    """(start, length, area start, area end) of every chunk of the header at
    `addr`, chunk 0 first, and whether it is version 2."""
    v2 = b[addr:addr + 4] == b"OHDR"
    if v2:
        fl = b[addr + 5]
        assert not fl & 0x04
        p = addr + 6 + (16 if fl & 0x20 else 0) + (4 if fl & 0x10 else 0)
        w = 1 << (fl & 3)
        size = int.from_bytes(b[p:p + w], "little")
        todo = [(addr, p + w + size + 4 - addr, p + w, p + w + size)]
    else:
        size = struct.unpack_from("<I", b, addr + 8)[0]
        todo = [(addr, 16 + size, addr + 16, addr + 16 + size)]
    out = []
    while todo:
        c = todo.pop(0)
        out.append(c)
        for at, t, _ in messages(b, c, v2):
            if t == 0x10:
                ca, cl = struct.unpack_from("<QQ", b, at + (4 if v2 else 8))
                todo.append((ca, cl, ca + 4, ca + cl - 4) if v2 else (ca, cl, ca, ca + cl))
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


def envelope(v2, size):
    if v2:
        return struct.pack("<BHB", 0, size, 0)
    return struct.pack("<HHB3B", 0, size, 0, 0, 0, 0)


def reseal(b, chunk, v2):
    if v2:
        end = chunk[0] + chunk[1] - 4
        b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[chunk[0]:end])))


def break_attribute(b, addr, name):
    """Give the attribute message named `name` version 9."""
    cs, v2 = chunks(b, addr)
    env = 4 if v2 else 8
    hits = [(c, at) for c in cs for at, t, size in messages(b, c, v2)
            if t == 0x0C and name in bytes(b[at + env:at + env + size])]
    assert len(hits) == 1, hits
    chunk, at = hits[0]
    b[at + env] = 9
    reseal(b, chunk, v2)


def split_null(b, addr):
    """Split the last null message of the header at `addr` in two."""
    cs, v2 = chunks(b, addr)
    env = 4 if v2 else 8
    picked = [(c, m) for c in cs for m in messages(b, c, v2)
              if m[1] == 0 and m[2] >= env + (0 if v2 else 8)]
    assert picked, addr
    chunk, (at, _, size) = picked[-1]
    first = size // 2 if v2 else 8 * (size // 16)
    b[at:at + env] = envelope(v2, first)
    b[at + env + first:at + 2 * env + first] = envelope(v2, size - first - env)
    reseal(b, chunk, v2)


OPENED = ["ks", "kg/d", "kg2"]
for libver, out in [("earliest", "kept_header_write_back_v1.h5"),
                    ("latest", "kept_header_write_back_v2.h5")]:
    with h5py.File(out, "w", libver=libver) as f:
        for name in ["ks", "untouched"]:
            f.create_dataset(name, data=np.arange(4, dtype="<i4"))
            f[name].attrs["pad"] = np.arange(16, dtype="<f8")
            f[name].attrs["zq_bad"] = np.int32(1)
            del f[name].attrs["pad"]
        g = f.create_group("kg")
        g.attrs["pad"] = np.arange(16, dtype="<f8")
        g.attrs["zq_gbad"] = np.int32(1)
        del g.attrs["pad"]
        g.create_dataset("d", data=np.arange(4, dtype="<i4"))
        g["d"].attrs["pad"] = np.arange(16, dtype="<f8")
        del g["d"].attrs["pad"]
        g2 = f.create_group("kg2")
        g2.attrs["pad"] = np.arange(16, dtype="<f8")
        g2.attrs["zq_gbad"] = np.int32(1)
        g2.attrs["pad2"] = np.int32(0)
        del g2.attrs["pad"]
        g2.create_dataset("e", data=np.arange(4, dtype="<i4"))
        g2["e"].attrs["pad"] = np.arange(16, dtype="<f8")
        del g2["e"].attrs["pad"]
    with h5py.File(out, "r") as f:
        addrs = {n: h5py.h5g.get_objinfo(f.id, n.encode()).objno[0]
                 for n in ["ks", "kg", "kg/d", "kg2", "kg2/e", "untouched"]}
    b = bytearray(open(out, "rb").read())
    for name, attr in [("ks", b"zq_bad\0"), ("untouched", b"zq_bad\0"), ("kg", b"zq_gbad\0"),
                       ("kg2", b"zq_gbad\0")]:
        break_attribute(b, addrs[name], attr)
    for addr in addrs.values():
        split_null(b, addr)
    open(out, "wb").write(b)

    closed = out.replace(".h5", "_libhdf5.h5")
    shutil.copy(out, closed)
    with h5py.File(closed, "r+") as f:
        for name in OPENED:
            f[name]
        for k in f["kg2"]:
            f["kg2"].get(k, getclass=True)
    visited = out.replace(".h5", "_libhdf5_visit.h5")
    shutil.copy(out, visited)
    with h5py.File(visited, "r+") as f:
        f.visititems(lambda name, obj: None)
    after = open(closed, "rb").read()
    after_visit = open(visited, "rb").read()
    print(out)
    for name, addr in addrs.items():
        blocks = [(c[0], c[1]) for c in chunks(b, addr)[0]]
        changed = any(b[a:a + n] != after[a:a + n] for a, n in blocks)
        visit = any(b[a:a + n] != after_visit[a:a + n] for a, n in blocks)
        print(f"    (\"{name}\", &{blocks}),  # changed: {changed}, by the visit: {visit}")

#!/usr/bin/env python3
"""Generate the fixtures of `tests/path_header_loads.rs`: groups whose headers
loading with the file open for writing changes, opened in a write session
through a path or by name, and the same files after libhdf5 opened them
read-write and closed.

  path_header_loads_v1.h5 : version-1 headers (libver earliest).
  path_header_loads_v2.h5 : version-2 headers (libver latest), each patched
                            chunk resealed.
    "g"          a group with attribute "keep" (1), its last null message
                 split in two, holding "d"
    "g/d"        int32[4], its null split
    "g2"         as "g", holding "e"; the session opens the group itself
    "g2/e"       int32[4], its null split
    "g3"         as "g", holding "t", a committed float64
    "g4"         as "g", holding "tm", float32 whose datatype message is
                 retyped as a 32-bit time type, which a write session's
                 reopen keeps by its bytes
    "untouched"  as "g", holding "u"; the session below does not open it
  *_libhdf5.h5 : each file after h5py opened "g/d", "g2", "g3/t" and
                 "g4/tm" read-write and closed it.

Prints, per file, the blocks of every object header, for the test's tables.

Regenerate with:  python3 gen_path_header_loads.py  (from this dir)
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



NAMES = ["g", "g/d", "g2", "g2/e", "g3", "g3/t", "g4", "g4/tm", "untouched",
         "untouched/u"]
for libver, out in [("earliest", "path_header_loads_v1.h5"),
                    ("latest", "path_header_loads_v2.h5")]:
    with h5py.File(out, "w", libver=libver) as f:
        for g, d in [("g", "d"), ("g2", "e"), ("g3", "t"), ("g4", "tm"), ("untouched", "u")]:
            grp = f.create_group(g)
            grp.attrs["pad"] = np.arange(16, dtype="<f8")
            grp.attrs["keep"] = np.int32(1)
            del grp.attrs["pad"]
            if d == "t":
                grp[d] = np.dtype("<f8")
                continue
            dtype = "<f4" if d == "tm" else "<i4"
            grp.create_dataset(d, data=np.arange(4, dtype=dtype))
            grp[d].attrs["pad"] = np.arange(16, dtype="<f8")
            del grp[d].attrs["pad"]
    with h5py.File(out, "r") as f:
        addrs = {n: h5py.h5g.get_objinfo(f.id, n.encode()).objno[0] for n in NAMES}
    b = bytearray(open(out, "rb").read())
    for name, addr in addrs.items():
        if name != "g3/t":
            split_null(b, addr)
    # Version 1, class 1 (float), 4 bytes: rewritten as a version-1 time type
    # of 32 bits (H5Odtype.c:280-282), the float's other property bytes left
    # unread.
    cs, v2 = chunks(b, addrs["g4/tm"])
    env = 4 if v2 else 8
    [(chunk, at)] = [(c, at + env) for c in cs for at, t, _ in messages(b, c, v2) if t == 0x03]
    assert b[at] == 0x11 and int.from_bytes(b[at + 4:at + 8], "little") == 4
    b[at:at + 10] = bytes([0x12, 0, 0, 0]) + b[at + 4:at + 8] + bytes([32, 0])
    reseal(b, chunk, v2)
    open(out, "wb").write(b)

    closed = out.replace(".h5", "_libhdf5.h5")
    shutil.copy(out, closed)
    with h5py.File(closed, "r+") as f:
        for name in ["g/d", "g2", "g3/t", "g4/tm"]:
            f[name]
    after = open(closed, "rb").read()
    print(out)
    for name, addr in addrs.items():
        blocks = [(c[0], c[1]) for c in chunks(b, addr)[0]]
        changed = any(b[s:s + n] != after[s:s + n] for s, n in blocks)
        print(f"    (\"{name}\", &{blocks}),  # changed: {changed}")

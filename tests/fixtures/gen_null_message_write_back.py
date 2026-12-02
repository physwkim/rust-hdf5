#!/usr/bin/env python3
"""Generate the fixtures of `tests/null_message_write_back.rs`: object headers
that loading with the file open for writing changes, and the same files after
libhdf5 opened those objects read-write and closed.

  null_message_write_back_v1.h5 : version-1 headers (libver earliest).
  null_message_write_back_v2.h5 : version-2 headers (libver latest), each
                                  patched chunk resealed.
    "chunk0"    int32[4], chunk 0's last null split in two; a v1 prefix still
                counts the merged count.
    "cont"      int32[4] with attributes, a null of a continuation chunk split.
    "unknown"   int32[4], chunk 0's last null made an unknown message 0xAB
                flagged mark-if-unknown (v1 reserved bytes 7).
    "untouched" as "chunk0"; the session below does not open it.
    "type"      a committed int64 whose attribute message is made a null,
                split.
  *_libhdf5.h5 : each file after h5py opened "chunk0", "cont", "unknown" and
                 "type" read-write and closed it.

Prints, per file, the blocks of every object header, for the test's tables.

Regenerate with:  python3 gen_null_message_write_back.py  (from this dir)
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


def envelope(v2, mtype, size, flags, reserved=0):
    if v2:
        return struct.pack("<BHB", mtype, size, flags)
    return struct.pack("<HHB3B", mtype, size, flags, reserved, reserved, reserved)


def patch(b, addr, where, unknown=False, of_type=0):
    """Split in two (or, with `unknown`, retype) the last message of type
    `of_type`, made a null, of the header at `addr` in chunk 0, in a
    continuation chunk, or in any chunk."""
    cs, v2 = chunks(b, addr)
    env = 4 if v2 else 8
    picked = [(c, m) for i, c in enumerate(cs)
              if where == "any" or (i > 0) == (where == "continuation")
              for m in messages(b, c, v2) if m[1] == of_type and m[2] >= env + (0 if v2 else 8)]
    assert picked, addr
    chunk, (at, _, size) = picked[-1]
    if unknown:
        b[at:at + env] = envelope(v2, 0xAB, size, 0x10, 7)
    else:
        first = size // 2 if v2 else 8 * (size // 16)
        b[at:at + env] = envelope(v2, 0, first, 0)
        b[at + env + first:at + 2 * env + first] = envelope(v2, 0, size - first - env, 0)
    if v2:
        end = chunk[0] + chunk[1] - 4
        b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[chunk[0]:end])))


OPENED = ["chunk0", "cont", "unknown", "type"]
for libver, out in [("earliest", "null_message_write_back_v1.h5"),
                    ("latest", "null_message_write_back_v2.h5")]:
    with h5py.File(out, "w", libver=libver) as f:
        for name in ["cont", "chunk0", "unknown", "untouched"]:
            f.create_dataset(name, data=np.arange(4, dtype="<i4"))
        f["type"] = np.dtype("<i8")
        for i in range(6):
            f["cont"].attrs[f"a{i}"] = np.arange(64, dtype="<f8")
        del f["cont"].attrs["a5"]
        f["type"].attrs["x"] = np.arange(4, dtype="<f8")
    with h5py.File(out, "r") as f:
        addrs = {n: h5py.h5g.get_objinfo(f.id, n.encode()).objno[0]
                 for n in OPENED + ["untouched"]}
    b = bytearray(open(out, "rb").read())
    patch(b, addrs["chunk0"], "chunk0")
    patch(b, addrs["cont"], "continuation")
    patch(b, addrs["unknown"], "chunk0", unknown=True)
    patch(b, addrs["untouched"], "chunk0")
    patch(b, addrs["type"], "any", of_type=0x0C)
    open(out, "wb").write(b)

    closed = out.replace(".h5", "_libhdf5.h5")
    shutil.copy(out, closed)
    with h5py.File(closed, "r+") as f:
        for name in OPENED:
            f[name]
    after = open(closed, "rb").read()
    print(out)
    for name, addr in addrs.items():
        blocks = [(c[0], c[1]) for c in chunks(b, addr)[0]]
        changed = any(b[a:a + n] != after[a:a + n] for a, n in blocks)
        assert changed == (name in OPENED), (out, name)
        print(f"    (\"{name}\", &{blocks}),")

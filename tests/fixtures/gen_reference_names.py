#!/usr/bin/env python3
"""Generate the fixtures of `tests/reference_names.rs`: objects reached by
more than one hard link, each the target of an object reference, so the
name a reference resolves to depends on which path libhdf5 meets first
(H5G_get_name_by_addr, H5Gname.c:1085-1151 at eeba6ab8).

  reference_names_v1.h5 : libver earliest; every group a symbol table,
                          walked in name order.
  reference_names_v2.h5 : libver latest; "dense" holds more links than a
                          compact group may, walked in hash order; every
                          other group compact, walked in message order.
    "zz"           group: dataset "d", committed type "t", group "sub".
    "aa", "dense"  groups linking "zz/d", "zz/t", "zz/sub" again.
    "k_first"      group created before "plain": links "orig", a dataset,
                   also linked as "/plain2" (v2 only).
    "plain"        int32[4], also linked as "k_after/alias" (v2 only).
    "k_after"      group created after "plain" (v2 only).
    "k_first" and "k_after" carry an attribute "zq_bad" of version 9, so
    a write session's reopen keeps them by their bytes.
    "refs"         object references to TARGETS that are in the file, in
                   that order.

Prints the name libhdf5 gives each reference, for the test's tables, and
for each edit of SESSIONS made in a write session of a copy of a fixture,
the names in that session and once it closes; 1.14.6 and 2.0 give the same.

Regenerate with:  python3 gen_reference_names.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil
import struct
import tempfile

import h5py
import numpy as np

TARGETS = ["zz/d", "zz/t", "zz/sub", "plain", "plain2"]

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
    """Give the attribute message named `name`, in the first chunk of the
    header at `addr`, version 9."""
    v2 = b[addr:addr + 4] == b"OHDR"
    if v2:
        fl = b[addr + 5]
        p = addr + 6 + (16 if fl & 0x20 else 0) + (4 if fl & 0x10 else 0)
        w = 1 << (fl & 3)
        size = int.from_bytes(b[p:p + w], "little")
        start, end, env = p + w, p + w + size, 4
    else:
        size = struct.unpack_from("<I", b, addr + 8)[0]
        start, end, env = addr + 16, addr + 16 + size, 8
    p = start
    while p + env <= end:
        t, n = (b[p], struct.unpack_from("<H", b, p + 1)[0]) if v2 else struct.unpack_from("<HH", b, p)
        if t == 0x0C and name in bytes(b[p + env:p + env + n]):
            b[p + env] = 9
            if v2:
                b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[addr:end])))
            return
        p += env + n
    raise AssertionError((addr, name))


def make(out, libver):
    with h5py.File(out, "w", libver=libver) as f:
        kept = []
        if libver == "latest":
            g = f.create_group("k_first")
            g.create_dataset("orig", data=np.arange(4, dtype="<i4"))
            kept.append("k_first")
        zz = f.create_group("zz")
        zz.create_dataset("d", data=np.arange(4, dtype="<i4"))
        zz["t"] = np.dtype("<i2")
        zz.create_group("sub")
        for name in ["aa", "dense"]:
            g = f.create_group(name)
            for t in ["d", "t", "sub"]:
                g[t] = zz[t]
        for i in range(12):
            f["dense"].create_group(f"pad{i}")
        f.create_dataset("plain", data=np.arange(4, dtype="<i4"))
        if libver == "latest":
            f["plain2"] = f["k_first/orig"]
            g = f.create_group("k_after")
            g["alias"] = f["plain"]
            kept.append("k_after")
        for name in kept:
            f[name].attrs["zq_bad"] = np.int32(1)
        targets = [t for t in TARGETS if t in f]
        refs = f.create_dataset("refs", (len(targets),), dtype=h5py.ref_dtype)
        for i, t in enumerate(targets):
            refs[i] = f[t].ref
    with h5py.File(out, "r") as f:
        addrs = {n: h5py.h5o.get_info(f[n].id).addr for n in kept}
    b = bytearray(open(out, "rb").read())
    for name in kept:
        break_attribute(b, addrs[name], b"zq_bad\0")
    open(out, "wb").write(b)
    with h5py.File(out, "r") as f:
        names = [h5py.h5r.get_name(r, f.id).decode() for r in f["refs"][()]]
    print(f"{out} ({h5py.version.hdf5_version}): {names}")


make("reference_names_v1.h5", "earliest")
make("reference_names_v2.h5", "latest")


def link_a0(f):
    g = f.create_group("a0")
    g["x"] = f["zz/d"]
    g["y"] = f["plain"]


SESSIONS = [
    ("reference_names_v2.h5", "zz/p2", lambda f: f["zz"].__setitem__("p2", f["plain"])),
    ("reference_names_v1.h5", "a0", link_a0),
    ("reference_names_v2.h5", "a0", link_a0),
    ("reference_names_v1.h5", "del aa", lambda f: f.__delitem__("aa")),
]


def names(f):
    out = []
    for r in f["refs"][()]:
        try:
            out.append(h5py.h5r.get_name(r, f.id).decode())
        except Exception:
            out.append("search failed")
    return out


with tempfile.TemporaryDirectory() as tmp:
    for fixture, edit, apply in SESSIONS:
        work = os.path.join(tmp, fixture)
        shutil.copy(fixture, work)
        with h5py.File(work, "r+") as f:
            apply(f)
            during = names(f)
        with h5py.File(work, "r") as f:
            after = names(f)
        print(f"{fixture} {edit!r}: {during} in session, {after} closed")

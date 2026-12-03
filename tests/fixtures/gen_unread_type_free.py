#!/usr/bin/env python3
"""Generate the fixtures of `tests/unread_type_free.rs`: committed types whose
attributes do not read, which libhdf5 cannot free.

  unread_type_free_v1.h5 (libver earliest), unread_type_free.h5 (latest):
    every committed type is int32 with attributes "good" (7) and "zq_bad",
    whose attribute message version is patched to 9 (each patched chunk of a
    version-2 header resealed)
    "t"      named once
    "t2"     named twice, also as "t2b"
    "gt"     a group holding "t3", that type's only name
    "t4"     named once, and shared by the dataset "d4" (int32[2])
    "tx"     named once, and the type of the attribute "a" (3) of the
             dataset "x" (int32[2])

Prints what libhdf5 does with each: the last name of "t", "gt" and, after
"t4" and "tx" lose their names, "d4" and "x"'s attribute "a" all fail to be
let go, as freeing the type decodes each of its messages
(H5O__delete_mesg, H5Omessage.c:1912 at eeba6ab8).

Regenerate with:  python3 gen_unread_type_free.py  (from this dir)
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

for libver, out in [("earliest", "unread_type_free_v1.h5"),
                    ("latest", "unread_type_free.h5")]:
    with h5py.File(out, "w", libver=libver) as f:
        f.create_group("gt")
        for name in ["t", "t2", "gt/t3", "t4", "tx"]:
            f[name] = np.dtype("<i4")
            f[name].attrs["good"] = np.int32(7)
            f[name].attrs["zq_bad"] = np.int32(1)
        f["t2b"] = f["t2"]
        f.create_dataset("d4", data=np.arange(2, dtype="<i4"), dtype=f["t4"])
        x = f.create_dataset("x", data=np.arange(2, dtype="<i4"))
        x.attrs.create("a", np.int32(3), dtype=f["tx"])
    b = bytearray(open(out, "rb").read())
    at = 0
    while (name := bytes(b).find(b"zq_bad\0", at)) >= 0:
        # The version byte: 8 bytes before the name in a version-1
        # attribute message, 9 in the version-3 one a latest file writes.
        version = name - (9 if libver == "latest" else 8)
        assert b[version] in (1, 3), b[version]
        patch(b, version, b"\x09", b"OHDR" if libver == "latest" else None)
        at = name + 1
    open(out, "wb").write(b)

    def attempt(path, *steps):
        shutil.copy(out, path)
        try:
            with h5py.File(path, "r+") as f:
                for step in steps:
                    step(f)
            return "ok"
        except Exception as e:
            return "fails: " + str(e).split("(")[-1].split(")")[0]
    print(out)
    probe = out.replace(".h5", "_probe.h5")
    for what, steps in [
        ("del t", [lambda f: f.__delitem__("t")]),
        ("del t2", [lambda f: f.__delitem__("t2")]),
        ("del gt", [lambda f: f.__delitem__("gt")]),
        ("del t4", [lambda f: f.__delitem__("t4")]),
        ("del t4, del d4", [lambda f: f.__delitem__("t4"), lambda f: f.__delitem__("d4")]),
        ("del tx, x.attrs[a] = 5",
         [lambda f: f.__delitem__("tx"), lambda f: f["x"].attrs.__setitem__("a", np.int32(5))]),
    ]:
        print(f"    {what}: {attempt(probe, *steps)}")
    import os
    os.remove(probe)

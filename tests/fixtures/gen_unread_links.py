#!/usr/bin/env python3
"""Generate the fixtures of `tests/unread_links.rs`: groups whose link storage
does not read, which libhdf5 opens and fails only when listed or looked into.

  unread_links_stab.h5    : libver earliest. "d" int64[4]; "good/in0".."in1";
                            "heap/in0".."in1" with the group's local heap
                            signature broken; "snod/n00".."n19" in four
                            symbol-table nodes, the second (n04..n07) with its
                            signature broken.
  unread_links_compact.h5 : libver latest. "d"; "good/in0".."in1";
                            "compact/in0".."in1" with in1's link message at
                            version 9; "dense/in0".."in11" with its fractal
                            heap signature broken.
  unread_links_root.h5    : libver earliest. "d" and "g" in a root group whose
                            local heap signature is broken.
  unread_links_ext.h5     : external links "e" -> unread_links_stab.h5:/d and
                            "eg" -> unread_links_stab.h5:/good.

Regenerate with:  python3 gen_unread_links.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import struct
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_chunk_recorded_size import patch  # noqa: E402


def addr(f, name):
    return h5py.h5o.get_info(f.id, name.encode()).addr


def stab(b, oh):
    """(B-tree, local heap) of the v1 object header at `oh`."""
    p = oh + 16
    while True:
        t, sz = struct.unpack("<HH", b[p:p + 4])
        if t == 0x11:
            return struct.unpack("<QQ", b[p + 8:p + 24])
        p += 8 + sz


def v2_messages(b, oh):
    """(type, body offset, size) of each message in v2 header chunk 0."""
    assert b[oh:oh + 4] == b"OHDR"
    flags = b[oh + 5]
    q = oh + 6 + (16 if flags & 0x20 else 0) + (4 if flags & 0x10 else 0)
    width = 1 << (flags & 3)
    end = q + width + int.from_bytes(b[q:q + width], "little")
    q += width
    hdr = 4 + (2 if flags & 0x04 else 0)
    while q < end:
        t, sz = b[q], struct.unpack("<H", b[q + 1:q + 3])[0]
        yield t, q + hdr, sz
        q += hdr + sz


def smash(b, at, sig):
    assert b[at:at + 4] == sig, (b[at:at + 4], sig)
    b[at:at + 4] = sig[:3] + b"X"


def fill(g, names):
    for i, n in enumerate(names):
        g[n] = np.arange(i + 1)


def stab_file():
    name = "unread_links_stab.h5"
    with h5py.File(name, "w", libver="earliest") as f:
        f["d"] = np.arange(4)
        fill(f.create_group("good"), ["in0", "in1"])
        fill(f.create_group("heap"), ["in0", "in1"])
        fill(f.create_group("snod"), [f"n{i:02d}" for i in range(20)])
        heap_oh, snod_oh = addr(f, "heap"), addr(f, "snod")
    b = bytearray(open(name, "rb").read())
    smash(b, stab(b, heap_oh)[1], b"HEAP")
    btree, heap = stab(b, snod_oh)
    assert b[btree + 5] == 0 and struct.unpack("<H", b[btree + 6:btree + 8])[0] == 4
    second = struct.unpack("<Q", b[btree + 24 + 8 + 16:btree + 24 + 16 + 16])[0]
    smash(b, second, b"SNOD")
    open(name, "wb").write(b)


def compact_file():
    name = "unread_links_compact.h5"
    with h5py.File(name, "w", libver="latest") as f:
        f["d"] = np.arange(4)
        fill(f.create_group("good"), ["in0", "in1"])
        fill(f.create_group("compact"), ["in0", "in1"])
        fill(f.create_group("dense"), [f"in{i}" for i in range(12)])
        compact_oh, dense_oh = addr(f, "compact"), addr(f, "dense")
    b = bytearray(open(name, "rb").read())
    body = next(at for t, at, sz in v2_messages(b, compact_oh)
                if t == 6 and b"in1" in bytes(b[at:at + sz]))
    patch(b, body, bytes([9]), b"OHDR")
    linfo = next(at for t, at, _ in v2_messages(b, dense_oh) if t == 2)
    fheap = linfo + 2 + (8 if b[linfo + 1] & 1 else 0)
    smash(b, struct.unpack("<Q", b[fheap:fheap + 8])[0], b"FRHP")
    open(name, "wb").write(b)


def root_file():
    name = "unread_links_root.h5"
    with h5py.File(name, "w", libver="earliest") as f:
        f["d"] = np.arange(4)
        f.create_group("g")
        root = addr(f, "/")
    b = bytearray(open(name, "rb").read())
    smash(b, stab(b, root)[1], b"HEAP")
    open(name, "wb").write(b)


def ext_file():
    with h5py.File("unread_links_ext.h5", "w", libver="latest") as f:
        f["e"] = h5py.ExternalLink("unread_links_stab.h5", "/d")
        f["eg"] = h5py.ExternalLink("unread_links_stab.h5", "/good")


if __name__ == "__main__":
    stab_file()
    compact_file()
    root_file()
    ext_file()

#!/usr/bin/env python3
"""Generate the fixture of `tests/snod_entries.rs`: symbol-table nodes with
one entry that does not read, which libhdf5 meets only on the lookups whose
binary search in the node probes it.

  snod_entries.h5 : libver earliest, so every group is a symbol table.
    "name"  : datasets "a", "b", "c" in one node, b's name offset past the
              end of the local heap.
    "path"  : datasets "n0".."n7" filling one node, n7's name offset past
              the end of the local heap.
    "value" : soft links "s0", "s1", "s2" to "/t0".., s1's value offset
              past the end of the local heap.

Regenerate with:  python3 gen_snod_entries.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import struct
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_unread_links import stab  # noqa: E402

NAME = "snod_entries.h5"
BAD = 0xFFFFFF


def entries(b, oh):
    """(entry offset, name) of every entry of the one node of the symbol
    table group at `oh`."""
    btree, heap = stab(b, oh)
    assert b[heap:heap + 4] == b"HEAP" and b[btree:btree + 4] == b"TREE"
    data = struct.unpack("<Q", b[heap + 24:heap + 32])[0]
    assert b[btree + 5] == 0 and struct.unpack("<H", b[btree + 6:btree + 8])[0] == 1
    node = struct.unpack("<Q", b[btree + 24 + 8:btree + 24 + 16])[0]
    assert b[node:node + 4] == b"SNOD"
    out = []
    for i in range(struct.unpack("<H", b[node + 6:node + 8])[0]):
        at = node + 8 + 40 * i
        off = struct.unpack("<Q", b[at:at + 8])[0]
        out.append((at, bytes(b[data + off:]).split(b"\0", 1)[0]))
    return out


def main():
    with h5py.File(NAME, "w", libver="earliest") as f:
        for group, names in (("name", "abc"), ("path", [f"n{i}" for i in range(8)])):
            g = f.create_group(group)
            for i, n in enumerate(names):
                g[n] = np.arange(i + 1)
        g = f.create_group("value")
        for i in range(3):
            g[f"s{i}"] = h5py.SoftLink(f"/t{i}")
        oh = {n: h5py.h5o.get_info(f.id, n.encode()).addr for n in ("name", "path", "value")}
    b = bytearray(open(NAME, "rb").read())
    for group, target, field in (("name", b"b", 0), ("path", b"n7", 0), ("value", b"s1", 24)):
        at = next(at for at, n in entries(b, oh[group]) if n == target)
        if field:
            assert struct.unpack("<I", b[at + 16:at + 20])[0] == 2
        b[at + field:at + field + (8 if field == 0 else 4)] = (
            struct.pack("<Q", BAD) if field == 0 else struct.pack("<I", BAD))
    open(NAME, "wb").write(b)


if __name__ == "__main__":
    main()

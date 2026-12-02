#!/usr/bin/env python3
"""Generate the fixture of `tests/dense_attr_heap_block.rs`: objects whose
dense attribute heap has a part that does not read, which libhdf5 counts
from the name index alone and fails only for the lookups that reach it.

  dense_attr_heap_block.h5 : libver latest. Groups whose attributes
                             "aNN" each hold 8 int64:
    "header" : 24 attributes, its fractal heap header's checksum broken.
    "block"  : 24 attributes, the second direct block of its heap (by heap
               offset) with its signature broken.
    "index"  : 40 attributes, so its name index has leaves under an
               internal root; the first leaf by address with its signature
               broken.

Regenerate with:  python3 gen_dense_attr_heap_block.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import re
import struct
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_unread_links import smash, v2_messages  # noqa: E402

NAME = "dense_attr_heap_block.h5"
COUNT = {"header": 24, "block": 24, "index": 40}


def ainfo_of(b, oh):
    """The fractal heap and name index addresses in the attribute info
    message of the header at `oh`."""
    ainfo = next(at for t, at, _ in v2_messages(b, oh) if t == 0x15)
    at = ainfo + 2 + (2 if b[ainfo + 1] & 1 else 0)
    return struct.unpack("<QQ", b[at:at + 16])


def root_of(b, bthd):
    """The root node address of the v2 B-tree whose header is at `bthd`."""
    assert b[bthd:bthd + 4] == b"BTHD"
    return struct.unpack("<Q", b[bthd + 16:bthd + 24])[0]


def direct_blocks(b, heap):
    """(address, block offset) of every direct block of the heap at `heap`."""
    out = []
    for m in re.finditer(b"FHDB", bytes(b)):
        at = m.start()
        if struct.unpack("<Q", b[at + 5:at + 13])[0] == heap:
            out.append((at, struct.unpack("<I", b[at + 13:at + 17])[0]))
    return sorted(out, key=lambda x: x[1])


def main():
    with h5py.File(NAME, "w", libver="latest") as f:
        for name, count in COUNT.items():
            g = f.create_group(name)
            for i in range(count):
                g.attrs[f"a{i:02d}"] = np.arange(8, dtype="<i8") + 100 * i
        oh = {n: h5py.h5o.get_info(f.id, n.encode()).addr for n in COUNT}
    b = bytearray(open(NAME, "rb").read())
    heap = {n: ainfo_of(b, a)[0] for n, a in oh.items()}
    index = {n: ainfo_of(b, a)[1] for n, a in oh.items()}

    frhp = heap["header"]
    assert b[frhp:frhp + 4] == b"FRHP" and b[frhp + 7:frhp + 9] == b"\0\0"
    # Unfiltered FRHP: the checksum is its last 4 of 146 bytes.
    b[frhp + 142] ^= 0xFF

    blocks = direct_blocks(b, heap["block"])
    assert len(blocks) >= 3, blocks
    smash(b, blocks[1][0], b"FHDB")

    root = root_of(b, index["index"])
    assert b[root:root + 4] == b"BTIN"
    others = {root_of(b, index[n]) for n in ("header", "block")}
    leaves = [m.start() for m in re.finditer(b"BTLF", bytes(b))
              if b[m.start() + 5] == 8 and m.start() not in others]
    assert len(leaves) >= 2, leaves
    smash(b, leaves[0], b"BTLF")
    open(NAME, "wb").write(b)


if __name__ == "__main__":
    main()

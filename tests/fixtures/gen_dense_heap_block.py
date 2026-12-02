#!/usr/bin/env python3
"""Generate the fixture of `tests/dense_heap_block.rs`: dense groups whose
fractal heap has one block that does not read, which libhdf5 fails only for
the names whose link lives in that block's span.

  dense_heap_block.h5 : libver latest. Three groups of soft links "in000".. :
    "direct"   : 60 links to "/target/NNN/ppp..", the fourth direct block of
                 its heap with its signature broken.
    "root"     : the first 40 of those links, its root indirect block's
                 signature broken.
    "indirect" : 150 links to "/NNN" + 3900 "p", in a heap deflated through
                 H5Pset_deflate on the group creation list so that it reaches
                 a child indirect block in a small file; that block's
                 signature broken.
    "message"  : 10 links to "/target/NNN", in its root direct block, with
                 the version of in005's link message set to 9 and the block's
                 checksum resealed.

Regenerate with:  python3 gen_dense_heap_block.py  (from this dir)
Requires h5py (libhdf5), whose libhdf5.so this loads for H5Pset_deflate.
"""
import ctypes
import glob
import os
import re
import struct
import sys

import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_chunk_recorded_size import lookup3  # noqa: E402
from gen_unread_links import smash, v2_messages  # noqa: E402

NAME = "dense_heap_block.h5"


def heap_of(b, oh):
    """The fractal heap address in the link info message of the header at
    `oh`."""
    linfo = next(at for t, at, _ in v2_messages(b, oh) if t == 2)
    at = linfo + 2 + (8 if b[linfo + 1] & 1 else 0)
    return struct.unpack("<Q", b[at:at + 8])[0]


def blocks(b, sig, heap):
    """(address, block offset) of every `sig` block of the heap at `heap`."""
    out = []
    for m in re.finditer(sig, bytes(b)):
        at = m.start()
        if struct.unpack("<Q", b[at + 5:at + 13])[0] == heap:
            out.append((at, struct.unpack("<I", b[at + 13:at + 17])[0]))
    return sorted(out, key=lambda x: x[1])


def reseal_direct(b, at, size):
    """Redo the checksum of the `size`-byte direct block at `at`: it follows
    the 4-byte block offset, and covers the block with itself zeroed."""
    field = at + 5 + 8 + 4
    image = bytearray(b[at:at + size])
    image[field - at:field - at + 4] = b"\0\0\0\0"
    b[field:field + 4] = struct.pack("<I", lookup3(bytes(image)))


def main():
    lib = ctypes.CDLL(glob.glob(os.path.join(sys.prefix, "lib", "libhdf5.so*"))[0])
    lib.H5Pset_deflate.argtypes = [ctypes.c_int64, ctypes.c_uint]
    with h5py.File(NAME, "w", libver="latest") as f:
        for name, count in (("direct", 60), ("root", 40)):
            g = f.create_group(name)
            for i in range(count):
                g[f"in{i:03d}"] = h5py.SoftLink(f"/target/{i:03d}/" + "p" * 20)
        gcpl = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
        assert lib.H5Pset_deflate(gcpl.id, 9) >= 0
        h5py.h5g.create(f.id, b"indirect", gcpl=gcpl)
        g = f["indirect"]
        for i in range(150):
            g[f"in{i:03d}"] = h5py.SoftLink(f"/{i:03d}" + "p" * 3900)
        g = f.create_group("message")
        for i in range(10):
            g[f"in{i:03d}"] = h5py.SoftLink(f"/target/{i:03d}")
        oh = {n: h5py.h5o.get_info(f.id, n.encode()).addr
              for n in ("direct", "root", "indirect", "message")}
    b = bytearray(open(NAME, "rb").read())
    heap = {n: heap_of(b, a) for n, a in oh.items()}
    smash(b, blocks(b, b"FHDB", heap["direct"])[3][0], b"FHDB")
    (root, offset), = blocks(b, b"FHIB", heap["root"])
    assert offset == 0
    smash(b, root, b"FHIB")
    (_, top), (child, offset) = blocks(b, b"FHIB", heap["indirect"])
    assert top == 0 and offset > 0
    smash(b, child, b"FHIB")
    (block, offset), = blocks(b, b"FHDB", heap["message"])
    assert offset == 0
    name = bytes(b).index(b"in005", block)
    msg = name - 4
    assert bytes(b[msg:name]) == bytes([1, 0x08, 1, 5])
    b[msg] = 9
    reseal_direct(b, block, 512)
    open(NAME, "wb").write(b)


if __name__ == "__main__":
    main()

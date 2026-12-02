#!/usr/bin/env python3
"""Generate the fixture of `tests/dense_attr_hash_collision.rs`: dense
attribute sets holding two names with one hash, "c498043" and "c978992",
one of them undecodable, whose lookup libhdf5 answers by where the bisection
of `H5B2__locate_record` lands (layouts from the ohdr panel's probe).

  dense_attr_hash_collision.h5 : libver latest. One int32[4] dataset per
      layout "n{N}_{bad}", N = 0..23 int32 fillers "f00".. beside the two
      colliders (padded with "g0".. to nine), so the single leaf of its name
      index holds 9..25 records; the collider `bad` has its datatype version
      patched to 9, which libhdf5 refuses to decode, and its heap block
      resealed.
  dense_attr_hash_collision.txt : one line per dataset: its name, the other
      collider, "read" or "fails" for that collider's lookup as bisection
      predicts it, and the record count.

Regenerate with:  python3 gen_dense_attr_hash_collision.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import re
import struct
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_attribute_beside_undecodable import lookup3, reseal_fhdb  # noqa: E402
from gen_unread_links import v2_messages  # noqa: E402

NAME = "dense_attr_hash_collision.h5"
PLAN = "dense_attr_hash_collision.txt"
A, B = "c498043", "c978992"
assert lookup3(A.encode()) == lookup3(B.encode())


def heap_of(b, oh):
    ainfo = next(at for t, at, _ in v2_messages(b, oh) if t == 0x15)
    at = ainfo + 2 + (2 if b[ainfo + 1] & 1 else 0)
    return struct.unpack("<Q", b[at:at + 8])[0]


def predict(names, bad, target):
    """Bisect the single leaf, sorted by (hash, name), for `target` as
    H5B2__locate_record does; a record compared by name reads its heap
    object, and the undecodable one fails the lookup."""
    recs = sorted((lookup3(x.encode()), x) for x in names)
    th = lookup3(target.encode())
    lo, hi, cmp = 0, len(recs), -1
    while lo < hi and cmp:
        mid = (lo + hi) // 2
        h, nm = recs[mid]
        if th != h:
            cmp = -1 if th < h else 1
        else:
            if nm == bad:
                return "fails"
            cmp = (target > nm) - (target < nm)
        if cmp < 0:
            hi = mid
        else:
            lo = mid + 1
    return "read"


def main():
    layouts = []
    with h5py.File(NAME, "w", libver="latest") as f:
        for n in range(24):
            for bad in (A, B):
                d = f.create_dataset(f"n{n}_{bad}", data=np.arange(4, dtype="<i4"))
                d.attrs.create("x", np.int32(0))
                for nm in [A, B] + [f"f{i:02d}" for i in range(n)]:
                    d.attrs[nm] = np.int32(7)
                del d.attrs["x"]
                for i in range(9 - 2 - n):
                    d.attrs[f"g{i}"] = np.int32(7)
                assert h5py.h5o.get_info(d.id).meta_size.attr.index_size > 0
                layouts.append((d.name[1:], bad, list(d.attrs), h5py.h5o.get_info(d.id).addr))
    b = bytearray(open(NAME, "rb").read())
    plan = []
    for ds, bad, names, oh in layouts:
        heap = heap_of(b, oh)
        hits = [m.start() for m in re.finditer(re.escape(bad.encode() + b"\x00"), bytes(b))
                if (blk := b.rfind(b"FHDB", 0, m.start())) >= 0
                and struct.unpack_from("<Q", b, blk + 5)[0] == heap]
        assert len(hits) == 1, (ds, hits)
        name = hits[0]
        v = name - 9
        nl = struct.unpack_from("<H", b, v + 2)[0]
        assert (b[v], nl) == (3, 8)
        blk, cs, size = reseal_fhdb(b, v)
        dt = name + nl
        b[dt] = (9 << 4) | (b[dt] & 0x0F)
        img = bytearray(b[blk:blk + size])
        img[cs - blk:cs - blk + 4] = bytes(4)
        struct.pack_into("<I", b, cs, lookup3(bytes(img)))
        target = A if bad == B else B
        plan.append(f"{ds} {target} {predict(names, bad, target)} {len(names)}")
    open(NAME, "wb").write(b)
    open(PLAN, "w").write("\n".join(plan) + "\n")


if __name__ == "__main__":
    main()

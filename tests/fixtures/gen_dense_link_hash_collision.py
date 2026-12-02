#!/usr/bin/env python3
"""Generate the fixture of `tests/dense_link_hash_collision.rs`: dense
groups holding two link names with one hash, "c498043" and "c978992", one
of them undecodable, whose lookup libhdf5 answers by where the bisection of
`H5B2__locate_record` lands.

  dense_link_hash_collision.h5 : libver latest. One group per layout
      "n{N}_{bad}", N = 0..23 soft links "f00".. to "/x" beside the two
      colliders (padded with "g0".. to nine, so the group is dense), whose
      name index is a single leaf of 9..25 records; the collider `bad` has
      its link message version patched to 9, which libhdf5 refuses to
      decode, and its heap block resealed.
  dense_link_hash_collision.txt : one line per group: its name, the other
      collider, "found" or "fails" for that collider's lookup as H5Lexists
      answers it on the libhdf5 that ran this (and as bisection predicts it),
      and the link count.

Regenerate with:  python3 gen_dense_link_hash_collision.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import re
import struct
import sys

import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_dense_attr_hash_collision import A, B, predict  # noqa: E402
from gen_dense_heap_block import blocks, heap_of, reseal_direct  # noqa: E402

NAME = "dense_link_hash_collision.h5"
PLAN = "dense_link_hash_collision.txt"


def main():
    layouts = []
    with h5py.File(NAME, "w", libver="latest") as f:
        for n in range(24):
            for bad in (A, B):
                g = f.create_group(f"n{n}_{bad}")
                names = [A, B] + [f"f{i:02d}" for i in range(n)]
                names += [f"g{i}" for i in range(9 - len(names))]
                for nm in names:
                    g[nm] = h5py.SoftLink("/x")
                layouts.append((g.name[1:], bad, names, h5py.h5o.get_info(g.id).addr))
    b = bytearray(open(NAME, "rb").read())
    for group, bad, _, oh in layouts:
        (block, offset), = blocks(b, b"FHDB", heap_of(b, oh))
        assert offset == 0
        hits = [m.start() for m in re.finditer(re.escape(bad.encode()), bytes(b[block:block + 512]))]
        assert len(hits) == 1, (group, hits)
        msg = block + hits[0] - 4
        assert bytes(b[msg:msg + 4]) == bytes([1, 0x08, 1, len(bad)]), group
        b[msg] = 9
        reseal_direct(b, block, 512)
    open(NAME, "wb").write(b)

    plan = []
    with h5py.File(NAME, "r") as f:
        for group, bad, names, _ in layouts:
            g = f[group]
            target = A if bad == B else B
            try:
                answer = "found" if g.id.links.exists(target.encode()) else "absent"
            except Exception:
                answer = "fails"
            assert answer == {"read": "found", "fails": "fails"}[predict(names, bad, target)]
            plan.append(f"{group} {target} {answer} {len(names)}")
    open(PLAN, "w").write("\n".join(plan) + "\n")


if __name__ == "__main__":
    main()

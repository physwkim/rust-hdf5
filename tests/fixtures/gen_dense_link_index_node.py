#!/usr/bin/env python3
"""Generate the fixture of `tests/dense_link_index_node.rs`: a dense group
whose link name index has a leaf that does not read, which libhdf5 meets
only in the lookups whose search descends into it (`H5B2_find`).

  dense_link_index_node.h5 : libver latest. Group "g" with 400 soft links
      "l000".."l399" to "/t/lNNN", so its name index has leaves under an
      internal root; the third leaf by address with a byte of its first
      record flipped, which breaks its checksum.
  dense_link_index_node.txt : one line per name looked up in "g": the 400
      links and 100 absent names "m000".."m099", each with "found", "absent"
      or "fails" as H5Lexists answers it on the libhdf5 that ran this.

Regenerate with:  python3 gen_dense_link_index_node.py  (from this dir)
Requires h5py (libhdf5).
"""
import re

import h5py

NAME = "dense_link_index_node.h5"
PLAN = "dense_link_index_node.txt"
LINKS = [f"l{i:03d}" for i in range(400)]
ABSENT = [f"m{i:03d}" for i in range(100)]


def main():
    with h5py.File(NAME, "w", libver="latest") as f:
        for name in LINKS:
            f[f"g/{name}"] = h5py.SoftLink(f"/t/{name}")

    b = bytearray(open(NAME, "rb").read())
    leaves = sorted(m.start() for m in re.finditer(b"BTLF", bytes(b)))
    assert len(leaves) >= 4, leaves
    b[leaves[2] + 6] ^= 0xFF
    open(NAME, "wb").write(b)

    plan = []
    with h5py.File(NAME, "r") as f:
        g = f["g"]
        for name in LINKS + ABSENT:
            try:
                answer = "found" if g.id.links.exists(name.encode()) else "absent"
            except Exception:
                answer = "fails"
            plan.append(f"{name} {answer}")
    open(PLAN, "w").write("\n".join(plan) + "\n")


if __name__ == "__main__":
    main()

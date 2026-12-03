#!/usr/bin/env python3
"""Generate the fixture of `tests/soft_link_dots.rs`: soft links whose
values hold `.`, `..` and doubled or trailing `/` components, which libhdf5
walks as `H5G__traverse_real` walks any path: `.` and empty components are
no step, `..` is a link name like any other.

  soft_link_dots.h5 : libver latest. Dataset "/g/s" (int32 0..2), and soft
      links "/g/up" -> "../g/s", "/g/rel" -> "./s", "/g/reldots" -> "s/.",
      "/g/relslash" -> "s//" (stored "s"), "/abs" -> "/g/./s".

Regenerate with:  python3 gen_soft_link_dots.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py
import numpy as np

NAME = "soft_link_dots.h5"


def main():
    with h5py.File(NAME, "w", libver="latest") as f:
        g = f.create_group("g")
        g.create_dataset("s", data=np.arange(3, dtype="<i4"))
        g["up"] = h5py.SoftLink("../g/s")
        g["rel"] = h5py.SoftLink("./s")
        g["reldots"] = h5py.SoftLink("s/.")
        g["relslash"] = h5py.SoftLink("s//")
        f["abs"] = h5py.SoftLink("/g/./s")


if __name__ == "__main__":
    main()

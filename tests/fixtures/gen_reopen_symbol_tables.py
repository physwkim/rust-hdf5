#!/usr/bin/env python3
"""Generate the fixtures of `tests/reopen_symbol_tables.rs`: libver="earliest"
files, whose groups keep their links in symbol tables (B-tree, SNODs, local
heap), as libhdf5 lays them out.

  stab_plain.h5  : int32 "d" = 0..100 in the root group.
  stab_groups.h5 : groups "g" (holding "x") and "h", and "d", so the root's
                   entries cache their tables.
  stab_links.h5  : 40 soft links, 5 of them then deleted (holes in the local
                   heap, several SNODs under one B-tree), a root attribute.

libhdf5 1.14.6 and 2.0 leave each byte for byte as it was after an r+ session
that changes nothing.

Regenerate with:  python3 gen_reopen_symbol_tables.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil

import h5py
import numpy as np

with h5py.File("stab_plain.h5", "w", libver="earliest") as f:
    f.create_dataset("d", data=np.arange(100, dtype="i4"))

with h5py.File("stab_groups.h5", "w", libver="earliest") as f:
    f.create_group("g").create_dataset("x", data=np.arange(5, dtype="i4"))
    f.create_group("h")
    f.create_dataset("d", data=np.arange(3, dtype="i4"))

with h5py.File("stab_links.h5", "w", libver="earliest") as f:
    f.create_dataset("d", data=np.arange(3, dtype="i4"))
    for i in range(40):
        f[f"s{39 - i:02}"] = h5py.SoftLink("/d")
    for i in (3, 11, 20, 28, 35):
        del f[f"s{i:02}"]
    f.attrs["a"] = 1

for name in ["stab_plain.h5", "stab_groups.h5", "stab_links.h5"]:
    assert open(name, "rb").read(9)[8] == 0
    shutil.copy(name, "tmp.h5")
    with h5py.File("tmp.h5", "r+"):
        pass
    assert open("tmp.h5", "rb").read() == open(name, "rb").read(), name
os.remove("tmp.h5")
print(f"{h5py.version.hdf5_version}: generated stab_plain.h5, stab_groups.h5, stab_links.h5")

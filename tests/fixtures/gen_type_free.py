#!/usr/bin/env python3
"""Generate the fixtures of `tests/type_free.rs`: committed datatypes whose
attributes share other types and hold storage of their own.

  type_free.h5 (libver latest, free space persisted),
  type_free_v1.h5 (libver earliest):
    "t"   int32, attribute "a" (3); shared by the dataset "d", by "tt"'s
          attribute "x" and by "tu"'s attribute "w", so 4 links
    "tt"  int16, attributes "x" (5, of type "t"), "z" (7, of type "tu")
    "tu"  int8, attribute "w" (6, of type "t"); its name is deleted, so only
          "tt"'s "z" keeps it
    "tv"  float32, a variable-length string attribute "s" and "k0".."k9",
          dense in the latest file

Prints what libhdf5 does when "tt" and "tv" are deleted: freeing "tt" frees
"tu" (`H5O__attr_delete`), so "t" is left with 2 links.

Regenerate with:  python3 gen_type_free.py  (from this dir)
Requires h5py (libhdf5).
"""
import shutil

import h5py
import numpy as np


def make(path, libver):
    kw = {"fs_strategy": "fsm", "fs_persist": True, "fs_threshold": 1} if libver == "latest" else {}
    with h5py.File(path, "w", libver=libver, **kw) as f:
        f["t"] = np.dtype("<i4")
        f["t"].attrs["a"] = np.int32(3)
        f.create_dataset("d", data=np.array([1, 2], dtype="<i4"), dtype=f["t"])
        f["tu"] = np.dtype("<i1")
        f["tu"].attrs.create("w", 6, dtype=f["t"])
        f["tt"] = np.dtype("<i2")
        f["tt"].attrs.create("x", 5, dtype=f["t"])
        f["tt"].attrs.create("z", 7, dtype=f["tu"])
        f["tv"] = np.dtype("<f4")
        f["tv"].attrs["s"] = "a string on the global heap"
        for i in range(10):
            f["tv"].attrs[f"k{i}"] = np.int32(i)
    with h5py.File(path, "a") as f:
        del f["tu"]


def state(path):
    with h5py.File(path, "r") as f:
        out = [f"{n} rc={h5py.h5o.get_info(f[n].id).rc}" for n in ["t", "tt", "tv"] if n in f]
        out.append(f"free={f.id.get_freespace()}")
        return "; ".join(out)


def delete(src, label):
    dst = src.replace(".h5", f"_{label}.tmp.h5")
    shutil.copy(src, dst)
    with h5py.File(dst, "r+") as f:
        del f["tt"]
        del f["tv"]
    print(f"  {label}: {state(dst)}")


for path, libver in [("type_free.h5", "latest"), ("type_free_v1.h5", "earliest")]:
    make(path, libver)
    print(f"{path} (libhdf5 {h5py.version.hdf5_version}): {state(path)}")
    delete(path, "delete")

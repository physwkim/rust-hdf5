#!/usr/bin/env python3
"""Generate the fixtures of `tests/name_bytes_refs.rs`: a root holding links
whose names are not UTF-8, and references to objects the name search
reaches first through such a link or through UTF-8 names only.

  name_bytes_refs.h5        : libver earliest, so the root is a symbol table
  name_bytes_refs_latest.h5 : libver latest, the root compact
  name_bytes_refs_dense.h5  : libver latest, "f00".."f09" (int64[1]) too, so
                              the root is dense
  name_bytes_refs_in*.h5    : the same three, all of it in a group "h" of
                              the root, the references through "h"
  each holding, int64[2] unless noted:
    a          y\\xe9 is a second hard link to it
    zz         b\\xff is a second hard link to it, first in name order
    caf\\xe9    group holding "d" and "e"; "ze" is a second hard link to e
    g          group holding "x"
  and the root's attribute "refs": object references to a, zz, caf\\xe9/d,
  caf\\xe9/e, caf\\xe9, g/x and g.

Prints the root's links, each reference's name and the visit of the file.

Regenerate with:  python3 gen_name_bytes_refs.py  (from this dir); with
file arguments it only prints those files' answers.
Requires h5py (libhdf5).
"""
import sys

import h5py
import numpy as np

FILES = {
    "name_bytes_refs.h5": ("earliest", False, False),
    "name_bytes_refs_latest.h5": ("latest", False, False),
    "name_bytes_refs_dense.h5": ("latest", True, False),
    "name_bytes_refs_in.h5": ("earliest", False, True),
    "name_bytes_refs_in_latest.h5": ("latest", False, True),
    "name_bytes_refs_in_dense.h5": ("latest", True, True),
}
CAFE = b"caf\xe9"
REFS = [b"a", b"zz", CAFE + b"/d", CAFE + b"/e", CAFE, b"g/x", b"g"]


def make(name, libver, dense, nested):
    with h5py.File(name, "w", libver=libver) as f:
        h = f.create_group("h") if nested else f
        if dense:
            for i in range(10):
                h[f"f{i:02}"] = np.arange(1)
        h["a"] = np.arange(2)
        h["zz"] = np.arange(2)
        h.id.links.create_hard(b"y\xe9", h.id, b"a")
        h.id.links.create_hard(b"b\xff", h.id, b"zz")
        cafe = h5py.h5g.create(h.id, CAFE)
        h5py.h5d.create(cafe, b"d", h5py.h5t.STD_I64LE, h5py.h5s.create_simple((2,)))
        h5py.h5d.create(cafe, b"e", h5py.h5t.STD_I64LE, h5py.h5s.create_simple((2,)))
        h.id.links.create_hard(b"ze", h.id, CAFE + b"/e")
        h.create_group("g")["x"] = np.arange(2)
        refs = [h5py.h5r.create(h.id, n, h5py.h5r.OBJECT) for n in REFS]
        f.attrs.create("refs", refs, dtype=h5py.ref_dtype)


def report(name):
    with h5py.File(name, "r") as f:
        print(h5py.version.hdf5_version, name)
        print("  root", list(f.id.__iter__()))
        print("  refs", [h5py.h5r.get_name(r, f.id) for r in f.attrs["refs"]])
        seen = []
        h5py.h5o.visit(f.id, lambda n: seen.append(n))
        print("  visit", seen)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for path in sys.argv[1:]:
            report(path)
    else:
        for name, (libver, dense, nested) in FILES.items():
            make(name, libver, dense, nested)
            report(name)

#!/usr/bin/env python3
"""Generate the fixtures of `tests/group_delete_link.rs`: links of every kind
deleted through group handles, as `H5Ldelete(group, name)` deletes them, and
print what each file holds afterwards and which deletes libhdf5 refuses.

  group_delete_link.h5 (libver earliest), and _latest.h5 (libver latest):
    x       : int32 0..2
    g       : group holding "d" (int32 0..3), "s" (soft -> /g/d),
              "e" (external -> elsewhere.h5:/z), "h" (hard link to /x),
              "t" (committed int16) and "sub" (group holding "y", int32 0..1)
    soft    : soft link to /g
    ext     : external link to group_delete_link_other.h5:/eg
  group_delete_link_other.h5:
    eg      : group holding "ed" (int32 0..2) and "keep" (int32 0..1)

The deletes, each "<group the handle is opened by> <name>":
    soft s, g e, g h, g t, g sub/y, g /x, ext ed, g d
and the refused ones: g "", g ".", g nope, g sub/nope.

Regenerate with:  python3 gen_group_delete_link.py  (from this dir); with a
directory argument it only prints the answers for the files there.
Requires h5py (libhdf5).
"""
import os
import shutil
import sys
import tempfile

import h5py
import numpy as np

OTHER = "group_delete_link_other.h5"
MAINS = {"earliest": "group_delete_link.h5", "latest": "group_delete_link_latest.h5"}
DELETES = [("soft", "s"), ("g", "e"), ("g", "h"), ("g", "t"), ("g", "sub/y"),
           ("g", "/x"), ("ext", "ed"), ("g", "d")]
REFUSED = [("g", ""), ("g", "."), ("g", "nope"), ("g", "sub/nope")]


def make(where):
    with h5py.File(os.path.join(where, OTHER), "w", libver="earliest") as o:
        eg = o.create_group("eg")
        eg["ed"] = np.arange(2, dtype="<i4")
        eg["keep"] = np.arange(1, dtype="<i4")
    for libver, name in MAINS.items():
        with h5py.File(os.path.join(where, name), "w", libver=libver) as f:
            f["x"] = np.arange(2, dtype="<i4")
            g = f.create_group("g")
            g["d"] = np.arange(3, dtype="<i4")
            g["s"] = h5py.SoftLink("/g/d")
            g["e"] = h5py.ExternalLink("elsewhere.h5", "/z")
            g["h"] = f["x"]
            g["t"] = np.dtype("<i2")
            g.create_group("sub")["y"] = np.arange(1, dtype="<i4")
            f["soft"] = h5py.SoftLink("/g")
            f["ext"] = h5py.ExternalLink(OTHER, "/eg")


def listing(f):
    out = []
    f.visit_links(out.append)
    return sorted(out)


def report(where):
    print(h5py.version.hdf5_version)
    for name in MAINS.values():
        scratch = tempfile.mkdtemp()
        for n in (name, OTHER):
            shutil.copy(os.path.join(where, n), scratch)
        cwd = os.getcwd()
        os.chdir(scratch)
        try:
            with h5py.File(name, "r+") as f:
                for group, link in REFUSED:
                    try:
                        f[group].id.unlink(link.encode())
                        print(f"  {name}: {group} {link!r} deleted")
                    except Exception as e:
                        print(f"  {name}: {group} {link!r} refused: {type(e).__name__}")
                for group, link in DELETES:
                    f[group].id.unlink(link.encode())
            with h5py.File(name, "r") as f:
                print(f"  {name}: {listing(f)}")
            with h5py.File(OTHER, "r") as o:
                print(f"  {OTHER}: {listing(o)}")
            with h5py.File(name, "r") as f:
                try:
                    f["g"].id.unlink(b"x")
                except Exception as e:
                    print(f"  {name} read-only: refused: {type(e).__name__}")
        finally:
            os.chdir(cwd)
            shutil.rmtree(scratch)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1])
    else:
        make(".")
        report(".")

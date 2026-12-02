#!/usr/bin/env python3
"""Generate the fixtures of `tests/link_name_bytes.rs`: groups holding a
link whose name, or soft link value, is not UTF-8, which libhdf5 compares,
lists and follows by its bytes.

  link_name_bytes.h5        : libver earliest, so every group is a symbol
                              table. "g" with datasets "a", b"caf\\xe9" and
                              "z", int64[2], the search of its one node
                              probing b"caf\\xe9" first; "s" with datasets
                              "a" and "z" and "v", a soft link to
                              b"/g/caf\\xe9"; "x" int64[2]. The root's
                              attribute "refs" holds object references to
                              g/a, g/z, s/a and x.
  link_name_bytes_latest.h5 : libver latest. "c" (compact) as "g" and "d"
                              as "g" with "f00".."f09" (int64[1]) too, so
                              dense; "cs" as "s" and "ds" as "s" with the
                              same ten, "v" naming b"/c/caf\\xe9"; "x";
                              "refs" to c/a, c/z, d/a, d/z, cs/a, ds/z and
                              x.

Prints how libhdf5 lists each group, answers each name, follows "v",
visits the file and names each reference.

Regenerate with:  python3 gen_link_name_bytes.py  (from this dir)
Requires h5py (libhdf5).
"""
import sys

import h5py
import numpy as np

NAME = "link_name_bytes.h5"
LATEST = "link_name_bytes_latest.h5"
NAMES = [b"a", b"caf\xe9", b"z"]
PROBES = NAMES + [b"zz", b"b", b"v"]


def group(f, name, dense):
    g = f.create_group(name)
    if dense:
        for i in range(10):
            g[f"f{i:02}"] = np.arange(1)
    return g


def fill(g, soft_to=None):
    if soft_to is None:
        for n in NAMES:
            g.create_dataset(n, data=np.arange(2))
    else:
        g["a"] = np.arange(2)
        g["z"] = np.arange(2)
        g.id.links.create_soft(b"v", soft_to)


def refs(f, names):
    f.attrs.create("refs", [f[n].ref for n in names], dtype=h5py.ref_dtype)


def main():
    with h5py.File(NAME, "w", libver="earliest") as f:
        fill(f.create_group("g"))
        fill(f.create_group("s"), b"/g/caf\xe9")
        f["x"] = np.arange(2)
        refs(f, ["g/a", "g/z", "s/a", "x"])
    with h5py.File(LATEST, "w", libver="latest") as f:
        fill(group(f, "c", False))
        fill(group(f, "d", True))
        fill(group(f, "cs", False), b"/c/caf\xe9")
        fill(group(f, "ds", True), b"/c/caf\xe9")
        f["x"] = np.arange(2)
        refs(f, ["c/a", "c/z", "d/a", "d/z", "cs/a", "ds/z", "x"])
    report(NAME)
    report(LATEST)


def report(path):
    with h5py.File(path, "r") as f:
        print(h5py.version.hdf5_version, path)
        for name in [n for n in ("g", "s", "c", "d", "cs", "ds") if n in f]:
            g = f[name]
            exists = {n: g.id.links.exists(n) for n in PROBES}
            soft = g.id.links.get_val(b"v") if exists[b"v"] else None
            follow = None
            if exists[b"v"]:
                follow = h5py.h5o.get_info(g.id, b"v").type
            print(" ", name, "listing", list(g.id.__iter__()),
                  "exists", exists, "v ->", soft, "type", follow)
        try:
            seen = []
            h5py.h5o.visit(f.id, lambda n: seen.append(n))
            print("  visit", seen)
        except Exception as e:
            print("  visit", type(e).__name__, e)
        print("  refs", [h5py.h5r.get_name(r, f.id) for r in f.attrs["refs"]])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1])
    else:
        main()

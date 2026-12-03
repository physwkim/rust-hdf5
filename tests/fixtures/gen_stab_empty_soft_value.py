#!/usr/bin/env python3
"""Generate the fixture of `tests/stab_empty_soft_value.rs`: a symbol-table
root holding a soft link whose entry names heap offset 0, the empty string,
as its value. `H5G__ent_to_link` takes the value as it finds it
(H5Gent.c:388-395), so libhdf5 lists, follows and opens the file r+.

  stab_empty_soft_value.h5 : libver earliest. "a" (int64[2]) and "v", the
                             soft link "/a" with its value offset set to 0.

Prints what libhdf5 reads, then adds "n" (int32 [1, 2]) to a copy r+ and to
"e" of `empty_link_name.h5`, and prints what it reads after.

Regenerate with:  python3 gen_stab_empty_soft_value.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil
import struct
import sys
import tempfile

import h5py
import numpy as np

NAME = "stab_empty_soft_value.h5"


def only(hits):
    assert len(hits) == 1, hits
    return hits[0]


def make():
    with h5py.File(NAME, "w", libver="earliest") as f:
        f["a"] = np.arange(2)
        f["v"] = h5py.SoftLink("/a")
    b = bytearray(open(NAME, "rb").read())
    entries = []
    for node in [i for i in range(len(b) - 4) if b[i:i + 4] == b"SNOD"]:
        count = struct.unpack_from("<H", b, node + 6)[0]
        entries += [node + 8 + 40 * k for k in range(count)]
    heaps = [struct.unpack_from("<Q", b, h + 24)[0]
             for h in range(len(b) - 4) if b[h:h + 4] == b"HEAP"]
    soft = only([e for e in entries if struct.unpack_from("<I", b, e + 16)[0] == 2])
    value = struct.unpack_from("<I", b, soft + 24)[0]
    assert any(bytes(b[d + value:d + value + 3]) == b"/a\0" for d in heaps)
    assert all(b[d] == 0 for d in heaps)
    struct.pack_into("<I", b, soft + 24, 0)
    open(NAME, "wb").write(b)


def state(path, group):
    with h5py.File(path, "r") as f:
        g = f[group]
        n = g["n"][()].tolist() if "n" in g else None
        return dict(links=list(g.keys()), v=g.get("v", getlink=True).path, n=n)


def add(path, group):
    with h5py.File(path, "r+") as f:
        f[group].create_dataset("n", data=np.array([1, 2], dtype="<i4"))


def report(path, group):
    v = h5py.version.hdf5_version
    print(v, path, group, state(path, group))
    with tempfile.TemporaryDirectory() as d:
        copy = os.path.join(d, "copy.h5")
        shutil.copy(path, copy)
        add(copy, group)
        print(v, path, group, "r+ add n:", state(copy, group))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        make()
    report(NAME, "/")
    report("empty_link_name.h5", "e")

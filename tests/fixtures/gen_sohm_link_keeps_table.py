#!/usr/bin/env python3
"""Replay the session of `tests/sohm_link_keeps_table.rs` through libhdf5.

With a path argument, prints what libhdf5 reports of that file: its root
links, whether "lnk" and "shared1" are one object and that object's link
count, the same for "lnk0" and "shared0", and every object's "cal"
attribute; then, on a copy, has libhdf5 add a dataset sharing that
dataspace and attribute through the table, and reads it back. Without one, makes a copy of sohm_named_attr.h5 (from
gen_sohm.c), links "lnk" to "/shared1" and "lnk0" to "/shared0" in it,
checks that the shared-message table's blocks kept their bytes, and prints
that report, which is the test's expectation.

Run from this dir. Requires h5py (libhdf5).
"""
import os
import shutil
import sys

import h5py
import numpy as np

SRC = "sohm_named_attr.h5"
TABLE = [(b"SMTB", 88, 38), (b"SMLI", 1125, 858), (b"FRHP", 1983, 146),
         (b"FHDB", 5892, 1024)]


def report(path):
    with h5py.File(path, "r") as f:
        print(sorted(f))
        print(*(x for a, b in [("lnk", "shared1"), ("lnk0", "shared0")]
                for x in (f[a].id == f[b].id, h5py.h5o.get_info(f[b].id).rc)))
        for name in sorted(f):
            print(name, f[name].attrs["cal"].tolist() if "cal" in f[name].attrs else "-")
    more = path + ".more"
    shutil.copy(path, more)
    with h5py.File(more, "r+") as f:
        d = f.create_dataset("more", data=np.arange(8, dtype="<i4"))
        d.attrs["cal"] = np.array([0.5, 1.5, 2.5])
    with h5py.File(more, "r") as f:
        print("more", f["more"][:].tolist(), f["more"].attrs["cal"].tolist())
    os.remove(more)


def main():
    shutil.copy(SRC, "tmp.h5")
    with h5py.File("tmp.h5", "r+") as f:
        f["lnk"] = f["shared1"]
        f["lnk0"] = f["shared0"]
    before, after = open(SRC, "rb").read(), open("tmp.h5", "rb").read()
    for sig, at, n in TABLE:
        assert before[at:at + 4] == sig and before[at:at + n] == after[at:at + n], sig
    report("tmp.h5")
    os.remove("tmp.h5")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1])
    else:
        main()

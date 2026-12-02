#!/usr/bin/env python3
"""Generate the fixtures of `tests/dataset_name.rs`: one dataset reached by
several paths, and print the name `H5Iget_name` gives each open and each
creation, and the file `H5Iget_file_id` gives each open.

  dataset_name.h5 (libver earliest):
    g       : group holding "d" (int32 0..3)
    alias   : hard link to g
    soft    : soft link to /g
    rel     : soft link to g/d
    dsoft   : soft link to /g/d
    dhard   : hard link to g/d
    ext     : external link to dataset_name_other.h5:/eg
    edirect : external link to dataset_name_other.h5:/eg/ed
  dataset_name_other.h5:
    eg      : group holding "ed" (int32 0..2)

Regenerate with:  python3 gen_dataset_name.py  (from this dir); with a
directory argument it only prints the answers for the files there.
Requires h5py (libhdf5).
"""
import os
import shutil
import sys
import tempfile

import h5py
import numpy as np

MAIN, OTHER = "dataset_name.h5", "dataset_name_other.h5"
OPENS = ["g/d", "/g/d", "alias/d", "soft/d", "rel", "dsoft", "dhard",
         "ext/ed", "edirect", "./g/./d", "g//d", "/alias//d"]
GROUP_OPENS = [("alias", "d"), ("soft", "d"), ("ext", "ed"), ("/", "dsoft")]
CREATES = [("/", "soft/m"), ("soft", "n"), ("alias", "n2"), ("ext", "x"),
           ("/", "ext/y")]


def make(where):
    with h5py.File(os.path.join(where, OTHER), "w", libver="earliest") as o:
        o.create_group("eg")["ed"] = np.arange(2, dtype="<i4")
    with h5py.File(os.path.join(where, MAIN), "w", libver="earliest") as f:
        g = f.create_group("g")
        g["d"] = np.arange(3, dtype="<i4")
        f["alias"] = g
        f["soft"] = h5py.SoftLink("/g")
        f["rel"] = h5py.SoftLink("g/d")
        f["dsoft"] = h5py.SoftLink("/g/d")
        f["dhard"] = g["d"]
        f["ext"] = h5py.ExternalLink(OTHER, "/eg")
        f["edirect"] = h5py.ExternalLink(OTHER, "/eg/ed")


def report(where):
    print(h5py.version.hdf5_version)
    cwd = os.getcwd()
    os.chdir(where)
    try:
        with h5py.File(MAIN, "r") as f:
            for path in OPENS:
                d = f[path]
                print(f"  open {path!r}: {d.name} in {os.path.basename(d.file.filename)}")
            for group, name in GROUP_OPENS:
                d = f[group][name]
                print(f"  open {group} {name!r}: {d.name}")
        scratch = tempfile.mkdtemp()
        for name in (MAIN, OTHER):
            shutil.copy(name, scratch)
        os.chdir(scratch)
        with h5py.File(MAIN, "r+") as f:
            for group, name in CREATES:
                d = f[group].create_dataset(name, data=np.arange(1, dtype="<i4"))
                print(f"  create {group} {name!r}: {d.name} in "
                      f"{os.path.basename(d.file.filename)}")
        shutil.rmtree(scratch)
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1])
    else:
        make(".")
        report(".")

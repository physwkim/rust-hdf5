#!/usr/bin/env python3
"""Generate the fixture of `tests/link_name_bytes.rs`: a symbol-table group
holding a link whose name is not UTF-8, which libhdf5 compares by its bytes.

  link_name_bytes.h5 : libver earliest. Group "g" with datasets "a",
                       b"caf\\xe9" and "z", int64[2]; the search of its one
                       symbol-table node probes b"caf\\xe9" first.

Prints how libhdf5 lists "g" and answers each name.

Regenerate with:  python3 gen_link_name_bytes.py  (from this dir)
Requires h5py (libhdf5).
"""
import sys

import h5py
import numpy as np

NAME = "link_name_bytes.h5"
NAMES = [b"a", b"caf\xe9", b"z"]


def main():
    with h5py.File(NAME, "w", libver="earliest") as f:
        g = f.create_group("g")
        for n in NAMES:
            g.create_dataset(n, data=np.arange(2))
    report(NAME)


def report(path):
    with h5py.File(path, "r") as f:
        g = f["g"]
        print(h5py.version.hdf5_version, "listing:", list(g.id.__iter__()))
        print({n: g.id.links.exists(n) for n in NAMES + [b"zz", b"b"]})


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1])
    else:
        main()

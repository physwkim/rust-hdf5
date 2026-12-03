#!/usr/bin/env python3
"""Generate the fixture of `tests/kept_header_version.rs`: a file with a
version-0 superblock holding version-2 object headers, as appending to a
classic file at libver latest leaves one.

  kept_header_version.h5, made at libver earliest, then reopened at latest:
    d0    int64 0..2, made at earliest: version-1 header
    g     group made at latest: version-2 header storing its times and the
          attribute phase change (6, 4); attribute "a" (1)
    g/e   int64 0..1, made at latest with times tracked: version-2 header

With a path argument, prints what libhdf5 then reports of g and g/e: header
version and flags, which times are set, the phase change, links and
attributes. Without one, also replays the test's session through libhdf5
and prints that report, which is the test's expectation.

Regenerate with:  python3 gen_kept_header_version.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil
import sys

import h5py
import numpy as np

OUT = "kept_header_version.h5"


def report(path):
    b = open(path, "rb").read()
    with h5py.File(path, "r") as f:
        for name in ["g", "g/e"]:
            obj = f[name]
            info = h5py.h5o.get_info(obj.id)
            at = info.addr
            version = 2 if b[at:at + 4] == b"OHDR" else b[at]
            flags = hex(b[at + 5]) if version == 2 else "-"
            times = [t != 0 for t in (info.atime, info.mtime, info.ctime, info.btime)]
            pl = obj.id.get_create_plist()
            print(name, f"v{version}", flags, times, pl.get_attr_phase_change(),
                  sorted(obj) if isinstance(obj, h5py.Group) else "-",
                  sorted((k, int(v)) for k, v in obj.attrs.items()))


def session(f):
    f["g/x"] = np.arange(4)
    f["g"].attrs["b"] = np.int32(2)
    f["g/e"].attrs["c"] = np.int32(3)


def main():
    with h5py.File(OUT, "w", libver="earliest") as f:
        f["d0"] = np.arange(3)
    with h5py.File(OUT, "r+", libver="latest") as f:
        gcpl = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
        gcpl.set_obj_track_times(True)
        gcpl.set_attr_phase_change(6, 4)
        h5py.h5g.create(f.id, b"g", None, gcpl)
        f["g"].attrs["a"] = np.int32(1)
        f["g"].create_dataset("e", data=np.arange(2), track_times=True)
    b = open(OUT, "rb").read()
    assert b[8] == 0, "superblock version"
    shutil.copy(OUT, "tmp.h5")
    with h5py.File("tmp.h5", "r+") as f:
        session(f)
    report("tmp.h5")
    os.remove("tmp.h5")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1])
    else:
        main()

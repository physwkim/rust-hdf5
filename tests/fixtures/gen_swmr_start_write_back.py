#!/usr/bin/env python3
"""Generate the fixtures of `tests/swmr_start_write_back.rs`: datasets whose
headers loading with the file open for writing changes, and the same file
after libhdf5 opened it for appending, opened "e", started SWMR writing and
closed. `H5Fstart_swmr_write` flushes (H5Fint.c:3837 at eeba6ab8) only what
is dirty or what a load changed; it rewrites no other header.

  swmr_start_write_back.h5 : libver latest. Datasets int32[4] 0..3 in
                             one-element chunks, unlimited, "e" (with
                             attribute "ea" = 3), "u" and "g/d", each with
                             its last null message split in two.
  swmr_start_write_back_libhdf5.h5 : the file after that session.

Prints the header blocks of each dataset, for the test.

Regenerate with:  python3 gen_swmr_start_write_back.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_null_message_write_back.py")).read()
exec(src[:src.index("OPENED = ")])
OUT = "swmr_start_write_back.h5"
NAMES = ["e", "u", "g/d"]

with h5py.File(OUT, "w", libver="latest") as f:
    f.create_group("g")
    for name in NAMES:
        f.create_dataset(name, data=np.arange(4, dtype="<i4"), chunks=(1,), maxshape=(None,))
        f[name].attrs["pad"] = np.arange(16, dtype="<f8")
        del f[name].attrs["pad"]
    f["e"].attrs["ea"] = np.int32(3)
with h5py.File(OUT, "r") as f:
    addrs = {n: h5py.h5g.get_objinfo(f.id, n.encode()).objno[0] for n in NAMES}
b = bytearray(open(OUT, "rb").read())
for addr in addrs.values():
    patch(b, addr, "any")
open(OUT, "wb").write(b)

closed = OUT.replace(".h5", "_libhdf5.h5")
shutil.copy(OUT, closed)
with h5py.File(closed, "r+", libver="latest") as f:
    f["e"]
    f.swmr_mode = True
after = open(closed, "rb").read()
print(h5py.version.hdf5_version)
for name, addr in addrs.items():
    blocks = [(c[0], c[1]) for c in chunks(b, addr)[0]]
    changed = any(b[a:a + n] != after[a:a + n] for a, n in blocks)
    print(f"    (\"{name}\", &{blocks}), changed: {changed}")

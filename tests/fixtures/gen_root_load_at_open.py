#!/usr/bin/env python3
"""Generate the fixtures of `tests/root_load_at_open.rs`: a classic file whose
root header loading with the file open for writing changes, and the same file
after libhdf5 opened it read-write and closed. `H5G_mkroot` loads the root
header at open when the superblock caches its symbol table (H5Groot.c:213-217
at eeba6ab8), so every read-write session writes those changes back.

  root_load_at_open.h5 : libver earliest. The root, with attribute "keep",
                         and dataset "d" int32[4] 0..3, each with its last
                         null message split in two.
  root_load_at_open_libhdf5.h5 : the file after a read-write open that only
                         closes it, through libhdf5's C API, so nothing but
                         the open loads a header.

Prints the root's and "d"'s header blocks, for the test.

Regenerate with:  python3 gen_root_load_at_open.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_null_message_write_back.py")).read()
exec(src[:src.index("OPENED = ")])
OUT = "root_load_at_open.h5"

with h5py.File(OUT, "w", libver="earliest") as f:
    f.attrs["pad"] = np.arange(16, dtype="<f8")
    f.attrs["keep"] = np.int32(1)
    del f.attrs["pad"]
    f.create_dataset("d", data=np.arange(4, dtype="<i4"))
    f["d"].attrs["pad"] = np.arange(16, dtype="<f8")
    del f["d"].attrs["pad"]
with h5py.File(OUT, "r") as f:
    addrs = {n: h5py.h5g.get_objinfo(f.id, n.encode()).objno[0] for n in ["/", "d"]}
b = bytearray(open(OUT, "rb").read())
for addr in addrs.values():
    patch(b, addr, "any")
open(OUT, "wb").write(b)

closed = OUT.replace(".h5", "_libhdf5.h5")
shutil.copy(OUT, closed)
h5py.h5f.open(closed.encode(), h5py.h5f.ACC_RDWR).close()
after = open(closed, "rb").read()
print(h5py.version.hdf5_version)
for name, addr in addrs.items():
    blocks = [(c[0], c[1]) for c in chunks(b, addr)[0]]
    changed = any(b[a:a + n] != after[a:a + n] for a, n in blocks)
    print(f"    (\"{name}\", &{blocks}), changed: {changed}")

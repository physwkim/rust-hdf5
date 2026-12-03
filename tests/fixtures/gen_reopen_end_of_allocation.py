#!/usr/bin/env python3
"""Generate the fixtures of `tests/reopen_end_of_allocation.rs`: files whose
superblock records an end of allocation (EOA) other than the file's length.

  eoa_tail_v{0,2,3}.h5 : int32 "d" = 0..100 at superblock version 0, 2 and 3,
                         then 4096 zero bytes past the EOA.
  eoa_contig_cut.h5    : libver="earliest", contiguous int32 "c" = 0..64, the
                         stored EOA moved to 8 bytes before the end of its data.
  eoa_before_base.h5   : libver="earliest" behind a 512-byte userblock, its
                         stored EOA set to 100, before the superblock.

libhdf5 1.14.6 and 2.0 read the tailed files and close an r+ session at the
EOA, refuse "c" as corrupt, and refuse to open the last file at all.

Regenerate with:  python3 gen_reopen_end_of_allocation.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil
import struct

import h5py
import numpy as np

TAIL = 4096


def stored_eoa(path):
    b = open(path, "rb").read(256)
    return struct.unpack_from("<Q", b, 40 if b[8] == 0 else 28)[0]


for v, libver in [(0, "earliest"), (2, ("v108", "v108")), (3, "latest")]:
    name = f"eoa_tail_v{v}.h5"
    with h5py.File(name, "w", libver=libver) as f:
        f.create_dataset("d", data=np.arange(100, dtype="i4"))
    eoa = stored_eoa(name)
    assert open(name, "rb").read(9)[8] == v and eoa == os.path.getsize(name)
    with open(name, "ab") as fh:
        fh.write(bytes(TAIL))
    with h5py.File(name, "r") as f:
        assert f["d"][:].tolist() == list(range(100))
    shutil.copy(name, "tmp.h5")
    with h5py.File("tmp.h5", "r+"):
        pass
    assert os.path.getsize("tmp.h5") == stored_eoa("tmp.h5") == eoa

with h5py.File("eoa_contig_cut.h5", "w", libver="earliest") as f:
    f.create_dataset("c", data=np.arange(64, dtype="i4"))
with h5py.File("eoa_contig_cut.h5", "r") as f:
    end = f["c"].id.get_offset() + f["c"].id.get_storage_size()
assert end == os.path.getsize("eoa_contig_cut.h5")
b = bytearray(open("eoa_contig_cut.h5", "rb").read())
struct.pack_into("<Q", b, 40, end - 8)
open("eoa_contig_cut.h5", "wb").write(b)

with h5py.File("eoa_before_base.h5", "w", libver="earliest", userblock_size=512) as f:
    f.create_dataset("c", data=np.arange(4, dtype="i4"))
b = bytearray(open("eoa_before_base.h5", "rb").read())
assert struct.unpack_from("<Q", b, 512 + 24)[0] == 512
struct.pack_into("<Q", b, 512 + 40, 100)
open("eoa_before_base.h5", "wb").write(b)

for name, path, mode in [("eoa_contig_cut.h5", "c", "r"), ("eoa_contig_cut.h5", "c", "r+"),
                         ("eoa_before_base.h5", None, "r"), ("eoa_before_base.h5", None, "r+")]:
    shutil.copy(name, "tmp.h5")
    try:
        with h5py.File("tmp.h5", mode) as f:
            f[path][...]
    except (OSError, KeyError) as e:
        print(f"{h5py.version.hdf5_version} {name} {mode}: refused: {e}")
        continue
    raise SystemExit(f"{name} {mode} read")
os.remove("tmp.h5")
print("generated eoa_tail_v{0,2,3}.h5, eoa_contig_cut.h5, eoa_before_base.h5")

#!/usr/bin/env python3
"""Generate the fixture of `tests/scaleoffset_nelmts_wrap.rs`.

  scaleoffset_nelmts_wrap.h5 (libver earliest, so no checksum to reseal):
    "wrapped"  int32[16], one chunk, scale-offset (integer, minbits chosen
               by libhdf5), values 0..15; its filter's element count
               (cd_values[2]) patched from 16 to 2^30 + 4, whose 4-byte
               elements make 2^32 + 16 bytes: 16 in a 32-bit size_t.
    "plain"    int32[4], contiguous, values 7..10, untouched.

Regenerate with:  python3 gen_scaleoffset_nelmts_wrap.py  (from this dir)
Requires h5py (libhdf5).
"""
import struct

import h5py
import numpy as np

OUT = "scaleoffset_nelmts_wrap.h5"
with h5py.File(OUT, "w", libver="earliest") as f:
    f.create_dataset("wrapped", data=np.arange(16, dtype="<i4"), chunks=(16,), scaleoffset=0)
    f.create_dataset("plain", data=np.arange(7, 11, dtype="<i4"))
b = bytearray(open(OUT, "rb").read())
cd = struct.pack("<5I", 2, 0, 16, 0, 4)
at = b.find(cd)
assert at > 0 and b.find(cd, at + 1) < 0
struct.pack_into("<I", b, at + 8, (1 << 30) + 4)
open(OUT, "wb").write(b)

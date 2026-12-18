#!/usr/bin/env python3
"""Generate the fixture of `tests/swmr_header_rewrite.rs`: a dataset whose
header libhdf5 spread over chunk 0 and three continuation chunks, as
`H5O__alloc` (H5Oalloc.c:1242 at 1.14.6) grows a header whose chunk 0 the
objects created after it keep from extending.

  swmr_header_blocks.h5 : libver latest. "data" uint8 (0, 4), chunks (1, 4),
                          unlimited rows, six compact float64[16]
                          attributes "a0_0" .. "a2_1" (k + 0..15), added two
                          at a time with a dataset "pad<k>" and a group
                          "g<k>" created before each pair.

Prints the header blocks of "data", for the test.

Regenerate with:  python3 gen_swmr_header_blocks.py  (from this dir)
Requires h5py (libhdf5).
"""
import os

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_null_message_write_back.py")).read()
exec(src[:src.index("OPENED = ")])
OUT = "swmr_header_blocks.h5"

with h5py.File(OUT, "w", libver="latest") as f:
    d = f.create_dataset("data", shape=(0, 4), maxshape=(None, 4), chunks=(1, 4), dtype="u1")
    for k in range(3):
        f.create_dataset(f"pad{k}", data=np.zeros(64, "u1"))
        f.create_group(f"g{k}")
        for j in range(2):
            d.attrs[f"a{k}_{j}"] = np.arange(16, dtype="f8") + k
with h5py.File(OUT, "r") as f:
    addr = h5py.h5g.get_objinfo(f.id, b"data").objno[0]
b = open(OUT, "rb").read()
print(h5py.version.hdf5_version)
print([(c[0], c[1]) for c in chunks(b, addr)[0]])

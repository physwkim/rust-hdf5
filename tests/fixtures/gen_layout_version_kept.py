#!/usr/bin/env python3
"""Generate the fixture of `tests/layout_version_kept.rs`: contiguous and
compact datasets whose layout message libhdf5 1.14.6 stores at version 4.

  layout_version_kept.h5 : libver ("v110", "latest"), so 1.14.6's
                           `H5D__layout_set_version` raises every layout to
                           the low bound's row, 4 (libhdf5 2.0 keeps these
                           at 3). int32[8]: "contig" holds 0..8, "empty" is
                           contiguous and never written, "compact" is
                           compact and holds 0..8.

Regenerate with libhdf5 1.14.6's h5py:  python3 gen_layout_version_kept.py
"""
import os
import sys

import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
assert h5py.version.hdf5_version == "1.14.6", h5py.version.hdf5_version

NAME = "layout_version_kept.h5"
with h5py.File(NAME, "w", libver=("v110", "latest")) as f:
    f.create_dataset("contig", data=np.arange(8, dtype="<i4"))
    f.create_dataset("empty", (8,), "<i4")
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_layout(h5d.COMPACT)
    d = h5d.create(f.id, b"compact", h5t.STD_I32LE, h5s.create_simple((8,)), dcpl=dcpl)
    d.write(h5s.ALL, h5s.ALL, np.arange(8, dtype="<i4"))

from layout_messages import layout  # noqa: E402

assert layout(NAME, "contig")[:4] == "0401", layout(NAME, "contig")
assert layout(NAME, "empty") == "0401" + "ff" * 8 + "2000000000000000", layout(NAME, "empty")
assert layout(NAME, "compact")[:8] == "04002000", layout(NAME, "compact")

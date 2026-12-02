#!/usr/bin/env python3
"""Generate the fixture of `tests/layout_single_chunk_version.rs`: single-chunk
datasets made by libhdf5 2.0 at libver latest, whose layout row is version 5.

  layout_single_chunk_v200.h5 : int32 4x3 in one 4x3 chunk, never written;
                                "single" deflate(6), layout version 5 (the
                                version `H5D__chunk_construct` prefers for a
                                filtered index); "single_n" unfiltered,
                                version 4.

Regenerate with libhdf5 2.0's h5py:  python3 gen_layout_single_chunk_version.py
"""
import os
import sys

import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
assert h5py.version.hdf5_version.startswith("2."), h5py.version.hdf5_version

NAME = "layout_single_chunk_v200.h5"
with h5py.File(NAME, "w", libver="latest") as f:
    f.create_dataset("single", (4, 3), "<i4", chunks=(4, 3), compression="gzip",
                     compression_opts=6)
    f.create_dataset("single_n", (4, 3), "<i4", chunks=(4, 3))

from layout_messages import layout  # noqa: E402

assert layout(NAME, "single")[:12] == "050202030104", layout(NAME, "single")
assert layout(NAME, "single_n")[:12] == "040200030104", layout(NAME, "single_n")

#!/usr/bin/env python3
"""Generate the fixture of `tests/scalar_max_shape.rs`: the one maximum a
scalar takes.

  scalar_max_shape.h5 : int32 scalar, never written, each made from
                        H5Screate_simple(0, dims, maxdims), the rank-0
                        maximum H5S_set_extent_simple drops:
      "contiguous"  the default layout
      "compact"     H5D_COMPACT
      "external"    s.raw, offset 0, 4 bytes
      "virtual"     All of "src" onto All of it
      "src"         int32 scalar 7
  Each stores the dataspace of a plain scalar. One rank covers the current
  and maximum dimensions in libhdf5, so it has no maximum of another rank;
  h5py refuses one ("Scalar datasets cannot be extended", "'maxshape' must
  have same rank as dataset shape").

Regenerate with:  python3 gen_scalar_max_shape.py  (from this dir)
"""
import os
import sys

import h5py
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layout_messages import messages  # noqa: E402

NAME = "scalar_max_shape.h5"
LAYOUTS = ["contiguous", "compact", "external", "virtual"]


def scalar():
    return h5py.h5s.create(h5py.h5s.SCALAR)


with h5py.File(NAME, "w") as f:
    f.create_dataset("src", data=np.int32(7))
    for layout in LAYOUTS:
        p = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        if layout == "compact":
            p.set_layout(h5py.h5d.COMPACT)
        elif layout == "external":
            p.set_external(b"s.raw", 0, 4)
        elif layout == "virtual":
            p.set_virtual(scalar(), b".", b"src", scalar())
        h5py.h5d.create(f.id, layout.encode(), h5py.h5t.STD_I32LE,
                        h5py.h5s.create_simple((), ()), dcpl=p)
    for shape, maxshape, why in [((), (4,), "Scalar datasets cannot be extended"),
                                 ((4,), (4, 9), "'maxshape' must have same rank")]:
        try:
            f.create_dataset("refused", shape=shape, maxshape=maxshape, dtype="<i4")
        except (TypeError, ValueError) as e:
            assert why in str(e), e
        else:
            raise SystemExit(f"maxshape {maxshape} accepted on {shape}")

buf = open(NAME, "rb").read()
with h5py.File(NAME, "r") as f:
    plain = dict(messages(buf, h5py.h5o.get_info(f.id, b"src").addr))[0x01]
    for layout in LAYOUTS:
        d = f[layout]
        assert d.id.get_space().get_simple_extent_type() == h5py.h5s.SCALAR, layout
        assert d.maxshape == (), layout
        space = dict(messages(buf, h5py.h5o.get_info(f.id, layout.encode()).addr))[0x01]
        assert space == plain, (layout, space.hex(), plain.hex())

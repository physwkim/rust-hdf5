#!/usr/bin/env python3
"""Generate the fixture of `tests/scalar_selection.rs`: a scalar dataset,
which libhdf5 reads whole but selects neither points nor a hyperslab of.

  scalar_selection.h5 :
      "s"  int32 scalar 7
  Its dataspace takes the all and none selections; H5Sselect_elements and
  H5Sselect_hyperslab refuse it ("point doesn't support H5S_SCALAR space",
  "hyperslab doesn't support H5S_SCALAR space").

Regenerate with:  python3 gen_scalar_selection.py  (from this dir)
"""
import h5py
import numpy as np

NAME = "scalar_selection.h5"

with h5py.File(NAME, "w") as f:
    f.create_dataset("s", data=np.int32(7))

with h5py.File(NAME, "r") as f:
    d = f["s"]
    assert d[()] == 7
    space = d.id.get_space()
    space.select_all()
    space.select_none()
    for refused, select in [
        ("point doesn't support H5S_SCALAR space",
         lambda: space.select_elements(np.zeros((1, 0), dtype="u8"))),
        ("hyperslab doesn't support H5S_SCALAR space",
         lambda: space.select_hyperslab((), ())),
    ]:
        try:
            select()
        except Exception as e:
            assert refused in str(e), e
        else:
            raise SystemExit(f"a scalar took a selection: {refused}")

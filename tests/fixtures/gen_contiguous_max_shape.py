#!/usr/bin/env python3
"""Generate the fixture of `tests/contiguous_max_shape.rs`: the maximum shapes
a contiguous (not external) dataset takes.

  contiguous_max_shape.h5 : int32 [4], contiguous, never written:
      "same"   maximum shape (4,)
      "nomax"  no maximum shape given
  Both store the dataspace maximum (4,). A maximum above the shape, (8,) or
  unlimited over [0], is refused ("extendible contiguous non-external
  dataset not allowed"), and one below it ("maxdims is smaller than dims").

Regenerate with:  python3 gen_contiguous_max_shape.py  (from this dir)
"""
import h5py

NAME = "contiguous_max_shape.h5"
REFUSED = [
    ("grow", (4,), (8,), "extendible contiguous non-external dataset not allowed"),
    ("unlimited", (0,), (h5py.h5s.UNLIMITED,), "extendible contiguous non-external dataset not allowed"),
    ("shrink", (4,), (2,), "maxdims is smaller than dims"),
]

with h5py.File(NAME, "w") as f:
    for name, maxshape in [("same", (4,)), ("nomax", None)]:
        h5py.h5d.create(f.id, name.encode(), h5py.h5t.STD_I32LE,
                        h5py.h5s.create_simple((4,), maxshape))
    for name, shape, maxshape, why in REFUSED:
        try:
            h5py.h5d.create(f.id, name.encode(), h5py.h5t.STD_I32LE,
                            h5py.h5s.create_simple(shape, maxshape))
        except Exception as e:
            assert why in str(e), (name, e)
        else:
            raise SystemExit(f"{name} accepted")

with h5py.File(NAME, "r") as f:
    assert sorted(f) == ["nomax", "same"], list(f)
    for name in f:
        assert f[name].maxshape == (4,), name
        assert f[name].id.get_create_plist().get_layout() == h5py.h5d.CONTIGUOUS, name

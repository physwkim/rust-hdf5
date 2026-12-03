#!/usr/bin/env python3
"""Generate the fixture of `tests/set_extent_layouts.rs`: what
`H5Dset_extent` does to a dataset that is not chunked. `H5D__set_extent`
refuses compact storage and contiguous storage without an external file
list (H5Dint.c:3077-3080 at eeba6ab8); a virtual dataset may grow, and
shrink as far as `H5D_virtual_check_min_dims` allows (:3174).

  set_extent_layouts.h5 : made by libhdf5 1.14.6 (2.0.0 encodes a VDS heap
      block 1.14.6 cannot read), libver latest.
      "s"  int32 (8,) of max (unlimited,), 0..7, chunked
      "s2" int32 (3, 6), 0..17, chunked
      "v"  virtual (8,) of max (unlimited,): "s"[0:8] onto [0:8]
      "u"  virtual (8,) of max (unlimited,): all of "s", unlimited, onto
           [0:], unlimited
      "f"  virtual (8,) of max (8,): "s"[0:4] onto [0:4]
      "w"  virtual (3, 6) of max (unlimited, unlimited): "s2"[0:3, 0:4]
           onto [0:3, 0:4]
      "k"  int32 (4,) contiguous, 0..3
      "c"  int32 (4,) compact, 0..3
  set_extent_layouts.txt : one line per case in CASES, then the external
      file list cases EFL: "<case> ok|ERR <session shape> <shape> <values>",
      the shape the open dataset reports after the call, then the shape and
      the values the file holds once closed and reopened.

Regenerate with:  python3 gen_set_extent_layouts.py  (from this dir),
under libhdf5 1.14.6; under 2.0.0 it checks that version answers alike.
Requires h5py (libhdf5), numpy.
"""
import os
import shutil
import tempfile

import h5py
import numpy as np
from h5py import h5d, h5f, h5p, h5s, h5t

U = h5s.UNLIMITED
NAME = "set_extent_layouts.h5"
PLAN = "set_extent_layouts.txt"

CASES = [
    ("v_grow", "v", (12,)),
    ("v_same", "v", (8,)),
    ("v_shrink_below", "v", (4,)),
    ("u_shrink", "u", (4,)),
    ("u_grow", "u", (12,)),
    ("f_grow", "f", (12,)),
    ("f_shrink", "f", (4,)),
    ("f_shrink_below", "f", (3,)),
    ("w_grow", "w", (5, 8)),
    ("w_shrink", "w", (3, 4)),
    ("w_shrink_below", "w", (2, 6)),
    ("k_shrink", "k", (2,)),
    ("c_shrink", "c", (2,)),
]
# Each external case: a dataset of 4 elements, 0..3, in one unlimited
# external file slot, under an unlimited maximum shape, set to `new`; a grow
# then writes `new[0]` elements, 10.. onward.
EFL = [("e_grow", (8,)), ("e_shrink", (2,))]


def hyperslab(dims, maxdims, start, count, block):
    s = h5s.create_simple(dims, maxdims)
    s.select_hyperslab(start, count, None, block)
    return s


def vds(f, name, dims, maxdims, vsel, src, ssel):
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_virtual(vsel, b".", src, ssel)
    h5d.create(f.id, name, h5t.STD_I32LE, h5s.create_simple(dims, maxdims), dcpl=dcpl)


def make():
    with h5py.File(NAME, "w", libver="latest") as f:
        f.create_dataset("s", data=np.arange(8, dtype="<i4"), maxshape=(None,), chunks=(4,))
        f.create_dataset("s2", data=np.arange(18, dtype="<i4").reshape(3, 6), chunks=(1, 6))
        vds(f, b"v", (8,), (U,), hyperslab((8,), (U,), (0,), (1,), (8,)),
            b"s", hyperslab((8,), (U,), (0,), (1,), (8,)))
        vds(f, b"u", (8,), (U,), hyperslab((8,), (U,), (0,), (U,), (1,)),
            b"s", hyperslab((8,), (U,), (0,), (U,), (1,)))
        vds(f, b"f", (8,), (8,), hyperslab((8,), (8,), (0,), (1,), (4,)),
            b"s", hyperslab((8,), (U,), (0,), (1,), (4,)))
        vds(f, b"w", (3, 6), (U, U), hyperslab((3, 6), (U, U), (0, 0), (1, 1), (3, 4)),
            b"s2", hyperslab((3, 6), (3, 6), (0, 0), (1, 1), (3, 4)))
        f.create_dataset("k", data=np.arange(4, dtype="<i4"))
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_layout(h5d.COMPACT)
        c = h5d.create(f.id, b"c", h5t.STD_I32LE, h5s.create_simple((4,)), dcpl=dcpl)
        c.write(h5s.ALL, h5s.ALL, np.arange(4, dtype="<i4"))


def shape(dims):
    return "x".join(str(d) for d in dims) or "scalar"


def held(path, name):
    with h5py.File(path, "r") as f:
        d = f[name]
        values = ",".join(str(v) for v in d[...].ravel().tolist())
        return f"{shape(d.shape)} {values}".rstrip()


def answer(path, name, new):
    with h5py.File(path, "r+") as f:
        d = f[name]
        try:
            d.id.set_extent(new)
            verdict = "ok"
        except (AttributeError, NameError, TypeError):
            raise
        except Exception:
            verdict = "ERR"
        session = shape(d.id.shape)
    return f"{verdict} {session} {held(path, name)}"


def efl_answer(tmp, case, new):
    path = os.path.join(tmp, f"{case}.h5")
    raw = os.path.join(tmp, f"{case}.raw")
    with h5py.File(path, "w") as f:
        d = f.create_dataset("e", data=np.arange(4, dtype="<i4"), maxshape=(None,),
                             external=[(raw, 0, h5f.UNLIMITED)])
        d.id.set_extent(new)
        session = shape(d.id.shape)
        if new[0] > 4:
            d[4:] = np.arange(10, 10 + new[0] - 4, dtype="<i4")
    return f"ok {session} {held(path, 'e')}"


def main():
    if h5py.version.hdf5_version == "1.14.6":
        make()
    plan = []
    with tempfile.TemporaryDirectory() as tmp:
        for case, name, new in CASES:
            copy = shutil.copy(NAME, os.path.join(tmp, f"{case}.h5"))
            plan.append(f"{case} {answer(copy, name, new)}")
        for case, new in EFL:
            plan.append(f"{case} {efl_answer(tmp, case, new)}")
    text = "\n".join(plan) + "\n"
    if h5py.version.hdf5_version == "1.14.6":
        open(PLAN, "w").write(text)
    else:
        assert open(PLAN).read() == text, text


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate the fixture of `tests/extend_layouts.rs`: what `H5Dextend` does
to a dataset that is not chunked. It raises each dimension to the larger of
the current and the asked size and hands the result to `H5D__set_extent`
(H5Ddeprec.c:267-269, :276 at eeba6ab8), so it takes the layouts that call
takes and keeps a dimension asked to shrink.

  extend_layouts.txt : one line per case in CASES, run on a copy of
      set_extent_layouts.h5 (see gen_set_extent_layouts.py), then the
      external file list cases EFL: "<case> ok|ERR <shape> <values>", the
      shape and the values the file holds once closed and reopened.

Regenerate with:  python3 gen_extend_layouts.py  (from this dir), under
libhdf5 1.14.6; under 2.0.0 it checks that version answers alike.
Requires h5py (libhdf5), numpy.
"""
import os
import shutil
import tempfile

import h5py
import numpy as np
from h5py import h5f

SOURCE = "set_extent_layouts.h5"
PLAN = "extend_layouts.txt"

CASES = [
    ("v_grow", "v", (10,)),
    ("v_less", "v", (4,)),
    ("f_grow", "f", (12,)),
    ("w_grow", "w", (3, 8)),
    ("w_mixed", "w", (2, 8)),
    ("k_grow", "k", (8,)),
    ("k_same", "k", (4,)),
    ("c_same", "c", (4,)),
]
# Each external case: a dataset of 4 elements, 0..3, in one unlimited
# external file slot, under an unlimited maximum shape, extended to `new`;
# the elements past 4 are then written 10.. onward.
EFL = [("e_grow", (8,)), ("e_less", (2,))]


def shape(dims):
    return "x".join(str(d) for d in dims) or "scalar"


def held(path, name):
    with h5py.File(path, "r") as f:
        d = f[name]
        values = ",".join(str(v) for v in d[...].ravel().tolist())
        return f"{shape(d.shape)} {values}".rstrip()


def answer(path, name, new):
    with h5py.File(path, "r+") as f:
        try:
            f[name].id.extend(new)
            verdict = "ok"
        except (AttributeError, NameError, TypeError):
            raise
        except Exception:
            verdict = "ERR"
    return f"{verdict} {held(path, name)}"


def efl_answer(tmp, case, new):
    path = os.path.join(tmp, f"{case}.h5")
    raw = os.path.join(tmp, f"{case}.raw")
    with h5py.File(path, "w") as f:
        d = f.create_dataset("e", data=np.arange(4, dtype="<i4"), maxshape=(None,),
                             external=[(raw, 0, h5f.UNLIMITED)])
        d.id.extend(new)
        n = d.id.shape[0]
        if n > 4:
            d[4:] = np.arange(10, 10 + n - 4, dtype="<i4")
    return f"ok {held(path, 'e')}"


def main():
    plan = []
    with tempfile.TemporaryDirectory() as tmp:
        for case, name, new in CASES:
            copy = shutil.copy(SOURCE, os.path.join(tmp, f"{case}.h5"))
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

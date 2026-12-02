#!/usr/bin/env python3
"""Generate the fixture of `tests/empty_name.rs`: libhdf5's answer to an
empty name in each call that takes an object, link or attribute name.
`H5VL_setup_name_args` and the per-call argument checks (H5G.c, H5D.c,
H5A.c, H5L.c, H5O.c, H5Tcommit.c, H5R.c) refuse it before any lookup.

  empty_name.h5 : libver latest. Root attribute "r", group "/g" with
      attribute "a", dataset "/d" (int32 0..2) with attribute "b",
      committed datatype "/t".
  empty_name.txt : one line per call in LOOKUPS (answered alike in "r" and
      "r+") and MUTATIONS (on a copy opened "r+"): its name and "ok" or
      "ERR" on the libhdf5 that ran this.

Regenerate with:  python3 gen_empty_name.py  (from this dir)
Requires h5py (libhdf5).
"""
import shutil
import tempfile

import h5py
import numpy as np

NAME = "empty_name.h5"
PLAN = "empty_name.txt"

I32 = h5py.h5t.STD_I32LE
SCALAR = h5py.h5s.create(h5py.h5s.SCALAR)

LOOKUPS = {
    "gopen_root": lambda f, g, d: h5py.h5g.open(f, b""),
    "gopen_group": lambda f, g, d: h5py.h5g.open(g, b""),
    "dopen": lambda f, g, d: h5py.h5d.open(f, b""),
    "topen": lambda f, g, d: h5py.h5t.open(f, b""),
    "lexists": lambda f, g, d: f.links.exists(b""),
    "lget_info": lambda f, g, d: f.links.get_info(b""),
    "aopen_root": lambda f, g, d: h5py.h5a.open(f, b""),
    "aopen_group": lambda f, g, d: h5py.h5a.open(g, b""),
    "aopen_dataset": lambda f, g, d: h5py.h5a.open(d, b""),
    "aopen_by_name_obj": lambda f, g, d: h5py.h5a.open(f, b"r", obj_name=b""),
    "oget_info_by_name": lambda f, g, d: h5py.h5o.get_info(f, b""),
}
MUTATIONS = {
    "gcreate": lambda f, g, d: h5py.h5g.create(f, b""),
    "dcreate": lambda f, g, d: h5py.h5d.create(f, b"", I32, h5py.h5s.create_simple((1,))),
    "tcommit": lambda f, g, d: I32.copy().commit(f, b""),
    "ldelete": lambda f, g, d: f.unlink(b""),
    "lcreate_soft_name": lambda f, g, d: f.links.create_soft(b"", b"/g"),
    "lcreate_soft_target": lambda f, g, d: f.links.create_soft(b"s", b""),
    "lcreate_hard_cur": lambda f, g, d: f.links.create_hard(b"h", f, b""),
    "lcreate_ext_obj": lambda f, g, d: f.links.create_external(b"e", b"x.h5", b""),
    "acreate_group": lambda f, g, d: h5py.h5a.create(g, b"", I32, SCALAR),
    "acreate_root": lambda f, g, d: h5py.h5a.create(f, b"", I32, SCALAR),
    "acreate_dataset": lambda f, g, d: h5py.h5a.create(d, b"", I32, SCALAR),
    "acreate_by_name_obj": lambda f, g, d: h5py.h5a.create(f, b"k", I32, SCALAR, obj_name=b""),
    "rcreate_object": lambda f, g, d: h5py.h5r.create(f, b"", h5py.h5r.OBJECT),
}


def make():
    with h5py.File(NAME, "w", libver="latest") as f:
        f.attrs["r"] = "root"
        f.create_group("g").attrs["a"] = np.int32(7)
        f.create_dataset("d", data=np.arange(3, dtype="<i4")).attrs["b"] = np.int32(8)
        f["t"] = np.dtype("<i2")


def answer(fn, *args):
    try:
        fn(*args)
        return "ok"
    except (AttributeError, NameError, TypeError):
        raise
    except Exception:
        return "ERR"


def run(path, mode, calls):
    with h5py.File(path, mode) as f:
        g = h5py.h5g.open(f.id, b"g")
        d = h5py.h5d.open(f.id, b"d")
        return [f"{name} {answer(fn, f.id, g, d)}" for name, fn in calls.items()]


def main():
    make()
    plan = run(NAME, "r", LOOKUPS)
    with tempfile.TemporaryDirectory() as tmp:
        copy = shutil.copy(NAME, tmp)
        assert run(copy, "r+", LOOKUPS) == plan
        plan += run(copy, "r+", MUTATIONS)
    open(PLAN, "w").write("\n".join(plan) + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate the fixtures of `tests/handle_names.rs`: one group reached by
several paths, to tell the name a handle is opened by from where it leads.

  handle_names.h5 (libver latest):
    g      : group holding "s" (group), "t" (committed int16), "x" (int64 0..2)
    alias  : hard link to g
    soft   : soft link to /g
    rel    : soft link to g/s
    ext    : external link to handle_names_other.h5:/eg
  handle_names_other.h5:
    eg     : group holding "ec" (group)

Regenerate with:  python3 gen_handle_names.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py
import numpy as np

with h5py.File("handle_names_other.h5", "w") as o:
    o.create_group("eg").create_group("ec")

with h5py.File("handle_names.h5", "w", libver="latest") as f:
    g = f.create_group("g")
    g.create_group("s")
    g["t"] = np.dtype("<i2")
    g["x"] = np.arange(3)
    f["alias"] = g
    f["soft"] = h5py.SoftLink("/g")
    f["rel"] = h5py.SoftLink("g/s")
    f["ext"] = h5py.ExternalLink("handle_names_other.h5", "/eg")

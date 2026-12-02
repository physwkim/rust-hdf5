#!/usr/bin/env python3
"""Generate the fixture of `tests/group_attr_handle_writes.rs`: attributes on
the root group and on a group, for a write session to write through the
handles it opens on them.

  group_attr_handle_writes.h5 (libver latest):
    /     attribute "r" (int32 1)
    g     a group with attribute "a" (int32 1)

Regenerate with:  python3 gen_group_attr_handle_writes.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py
import numpy as np

with h5py.File("group_attr_handle_writes.h5", "w", libver="latest") as f:
    f.attrs.create("r", np.int32(1))
    f.create_group("g").attrs.create("a", np.int32(1))

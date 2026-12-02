#!/usr/bin/env python3
"""Generate the fixtures of `tests/null_dataspace_fill.rs`: a NULL dataspace
given a fill value, a fill time or both, under each layout it takes.

  null_dataspace_fill_{earliest,latest}.h5 : made with that libver bound,
                                             int32, H5S_NULL, never written:
      "<layout>.<fill>" for layout in contiguous, compact, external (n.raw,
      offset 0, 16 bytes), virtual (H5Pset_layout, then All of "src_e" onto
      All of the NULL extent, as h5py's create_virtual_dataset does), and
      fill in:
          "value"        fill value 5
          "alloc"        fill time H5D_FILL_TIME_ALLOC
          "never"        fill time H5D_FILL_TIME_NEVER
          "value_never"  fill value 5, fill time H5D_FILL_TIME_NEVER
      "src_e"  int32 [0] of max [unlimited], chunks of 1: the source
  Each is accepted, stores its fill value and fill time as any other
  dataset of its layout does, and reads back as an empty selection.

Regenerate with:  python3 gen_null_dataspace_fill.py  (from this dir)
"""
import h5py
import numpy as np

LAYOUTS = ["contiguous", "compact", "external", "virtual"]
FILLS = ["value", "alloc", "never", "value_never"]


def null():
    return h5py.h5s.create(h5py.h5s.NULL)


def dcpl(layout, fill):
    p = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    if layout == "compact":
        p.set_layout(h5py.h5d.COMPACT)
    elif layout == "external":
        p.set_external(b"n.raw", 0, 16)
    elif layout == "virtual":
        p.set_layout(h5py.h5d.VIRTUAL)
        p.set_virtual(null(), b".", b"src_e", null())
    if "value" in fill:
        p.set_fill_value(np.array(5, "<i4"))
    if fill == "alloc":
        p.set_fill_time(h5py.h5d.FILL_TIME_ALLOC)
    if "never" in fill:
        p.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
    return p


for libver in ["earliest", "latest"]:
    name = f"null_dataspace_fill_{libver}.h5"
    with h5py.File(name, "w", libver=libver) as f:
        f.create_dataset("src_e", shape=(0,), maxshape=(None,), dtype="<i4", chunks=(1,))
        for layout in LAYOUTS:
            for fill in FILLS:
                h5py.h5d.create(f.id, f"{layout}.{fill}".encode(), h5py.h5t.STD_I32LE,
                                null(), dcpl=dcpl(layout, fill))

    with h5py.File(name, "r") as f:
        for layout in LAYOUTS:
            for fill in FILLS:
                d = f[f"{layout}.{fill}"]
                p = d.id.get_create_plist()
                assert d.id.get_space().get_simple_extent_type() == h5py.h5s.NULL
                assert p.fill_value_defined() == (
                    h5py.h5d.FILL_VALUE_USER_DEFINED if "value" in fill
                    else h5py.h5d.FILL_VALUE_DEFAULT), (layout, fill)
                assert p.get_fill_time() == {
                    "value": h5py.h5d.FILL_TIME_IFSET, "alloc": h5py.h5d.FILL_TIME_ALLOC,
                    "never": h5py.h5d.FILL_TIME_NEVER, "value_never": h5py.h5d.FILL_TIME_NEVER,
                }[fill], (layout, fill)
                assert isinstance(d[()], h5py.Empty), (layout, fill)

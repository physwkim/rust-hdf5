#!/usr/bin/env python3
"""Generate the fixture of `tests/virtual_early_allocation.rs`: virtual
datasets made with H5Pset_alloc_time(H5D_ALLOC_TIME_EARLY), which libhdf5
records although a virtual dataset has no storage to allocate
(H5D__alloc_storage).

  virtual_early_allocation.h5 :
      "src"         int32 [4] = 1, 2, 3, 4
      "src_s"       int32 scalar 7
      "src_e"       int32 [0] of max [unlimited], chunks of 1
      "vds"         int32 [4], All of "src", early           -> 1, 2, 3, 4
      "vds_scalar"  int32 scalar, All of "src_s", early      -> 7
      "vds_null"    int32 NULL, All of "src_e", early        -> no element
      "vds_late"    int32 [4], All of "src", H5Pset_layout(H5D_VIRTUAL)
                    first, as h5py's create_virtual_dataset: incremental
  Each "early" one stores allocation time early (1) in its fill value
  message.

Regenerate with:  python3 gen_virtual_early_allocation.py  (from this dir)
"""
import h5py
import numpy as np

NAME = "virtual_early_allocation.h5"
I4 = h5py.h5t.STD_I32LE


def space(kind):
    if kind == "simple":
        return h5py.h5s.create_simple((4,))
    return h5py.h5s.create(h5py.h5s.SCALAR if kind == "scalar" else h5py.h5s.NULL)


def vds(f, name, kind, src, early):
    p = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    if not early:
        p.set_layout(h5py.h5d.VIRTUAL)
    p.set_virtual(space(kind), b".", src.encode(), space(kind))
    if early:
        p.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    h5py.h5d.create(f.id, name.encode(), I4, space(kind), dcpl=p)


with h5py.File(NAME, "w") as f:
    f.create_dataset("src", data=np.arange(1, 5, dtype="<i4"))
    f.create_dataset("src_s", data=np.int32(7))
    f.create_dataset("src_e", shape=(0,), maxshape=(None,), dtype="<i4", chunks=(1,))
    vds(f, "vds", "simple", "src", True)
    vds(f, "vds_scalar", "scalar", "src_s", True)
    vds(f, "vds_null", "null", "src_e", True)
    vds(f, "vds_late", "simple", "src", False)

with h5py.File(NAME, "r") as f:
    for name, want in [("vds", h5py.h5d.ALLOC_TIME_EARLY), ("vds_scalar", h5py.h5d.ALLOC_TIME_EARLY),
                       ("vds_null", h5py.h5d.ALLOC_TIME_EARLY), ("vds_late", h5py.h5d.ALLOC_TIME_INCR)]:
        assert f[name].id.get_create_plist().get_alloc_time() == want, name
    assert f["vds"][()].tolist() == [1, 2, 3, 4]
    assert f["vds_scalar"][()] == 7
    assert isinstance(f["vds_null"][()], h5py.Empty)

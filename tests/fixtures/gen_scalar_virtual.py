#!/usr/bin/env python3
"""Generate the fixture of `tests/scalar_virtual.rs`: virtual datasets with a
scalar dataspace, or with a scalar source.

  scalar_virtual.h5 :
      "src"           int32 scalar 7
      "src16"         int16 scalar -3
      "row"           int32 [4] = 10, 11, 12, 13
      "src_compact"   int32 scalar 5, compact
      "src_unwritten" int32 scalar, fill value 4, never written
      "vds"           int32 scalar, All of "src" onto All of it      -> 7
      "vds_cast"      int32 scalar, All of "src16" onto All of it    -> -3
      "vds_missing"   int32 scalar, fill value 9, All of "absent"    -> 9
      "vds_from_row"  int32 scalar, element 2 of "row" onto All      -> 12
      "vds_compact"   int32 scalar, All of "src_compact" onto All    -> 5
      "vds_unwritten" int32 scalar, All of "src_unwritten" onto All  -> 4
      "vds_row"       int32 [3], fill value -1, All of "src" onto
                      element 1                                      -> -1, 7, -1
  Every mapping is in this file (source file name ".").

Regenerate with:  python3 gen_scalar_virtual.py  (from this dir)
"""
import h5py
import numpy as np

NAME = "scalar_virtual.h5"
I4, I2 = h5py.h5t.STD_I32LE, h5py.h5t.STD_I16LE
EXPECTED = {
    "vds": 7,
    "vds_cast": -3,
    "vds_missing": 9,
    "vds_from_row": 12,
    "vds_compact": 5,
    "vds_unwritten": 4,
    "vds_row": [-1, 7, -1],
}


def scalar():
    return h5py.h5s.create(h5py.h5s.SCALAR)


def element(n, i):
    s = h5py.h5s.create_simple((n,))
    s.select_hyperslab((i,), (1,))
    return s


def vds(f, name, space, mappings, fill=None):
    p = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    for vspace, src, srcspace in mappings:
        p.set_virtual(vspace, b".", src.encode(), srcspace)
    if fill is not None:
        p.set_fill_value(np.array(fill, "<i4"))
    h5py.h5d.create(f.id, name.encode(), I4, space, dcpl=p)


with h5py.File(NAME, "w") as f:
    f.create_dataset("src", data=np.int32(7))
    f.create_dataset("src16", data=np.int16(-3))
    f.create_dataset("row", data=np.arange(10, 14, dtype="<i4"))
    compact = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    compact.set_layout(h5py.h5d.COMPACT)
    h5py.h5d.create(f.id, b"src_compact", I4, scalar(), dcpl=compact).write(
        h5py.h5s.ALL, h5py.h5s.ALL, np.array(5, "<i4"))
    unwritten = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    unwritten.set_fill_value(np.array(4, "<i4"))
    h5py.h5d.create(f.id, b"src_unwritten", I4, scalar(), dcpl=unwritten)
    vds(f, "vds", scalar(), [(scalar(), "src", scalar())])
    vds(f, "vds_cast", scalar(), [(scalar(), "src16", scalar())])
    vds(f, "vds_missing", scalar(), [(scalar(), "absent", scalar())], fill=9)
    vds(f, "vds_from_row", scalar(), [(scalar(), "row", element(4, 2))])
    vds(f, "vds_compact", scalar(), [(scalar(), "src_compact", scalar())])
    vds(f, "vds_unwritten", scalar(), [(scalar(), "src_unwritten", scalar())])
    vds(f, "vds_row", h5py.h5s.create_simple((3,)), [(element(3, 1), "src", scalar())], fill=-1)

with h5py.File(NAME, "r") as f:
    for name, want in EXPECTED.items():
        got = f[name][()]
        assert np.array_equal(got, want), (name, got)
        assert f[name].is_virtual, name
    assert f["src_compact"].id.get_create_plist().get_layout() == h5py.h5d.COMPACT
    assert f["src_unwritten"].id.get_storage_size() == 0

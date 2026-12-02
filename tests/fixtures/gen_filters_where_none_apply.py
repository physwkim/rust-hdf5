#!/usr/bin/env python3
"""Generate the fixture of `tests/filters_where_none_apply.rs`: what H5Dcreate
makes of a filter on a dataset no filter applies to, a scalar or NULL
dataspace or (1.14.6 and 2.0) a variable-length type (`H5Z_ignore_filters`).

  filters_where_none_apply.h5 : never written, each made with deflate (an
                                optional filter) unless noted:
      "scalar"          int32 scalar, contiguous
      "scalar_shuffle"  int32 scalar, contiguous, shuffle
      "scalar_compact"  int32 scalar, compact
      "scalar_external" int32 scalar, in scalar_external.raw
      "scalar_virtual"  int32 scalar, virtual, mapping "src_s"
      "null"            int32 NULL, contiguous
      "vstr_compact"    vlen str [4], compact
      "vstr_external"   vlen str [4], in vstr_external.raw
      "vstr_chunked"    vlen str [4], chunks of 2
      "empty"           int32 [4], contiguous, no filter
      "empty_compact"   int32 [4], compact, no filter
      "src_s"           int32 scalar 7, the virtual source
  Only "vstr_chunked" stores a filter pipeline message: the filter is set
  aside, and only a chunked layout keeps it. The same with fletcher32, a
  mandatory filter, is refused: "not suitable for filters".

Regenerate with:  python3 gen_filters_where_none_apply.py  (from this dir)
"""
import os
import sys

import h5py

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layout_messages import messages  # noqa: E402

NAME = "filters_where_none_apply.h5"
SCALAR, NULL = h5py.h5s.SCALAR, h5py.h5s.NULL
I4 = h5py.h5t.STD_I32LE
VSTR = h5py.h5t.py_create(h5py.string_dtype(), logical=True)
DATASETS = [  # name, dataspace, type, storage, filter
    ("scalar", SCALAR, I4, "contiguous", "deflate"),
    ("scalar_shuffle", SCALAR, I4, "contiguous", "shuffle"),
    ("scalar_compact", SCALAR, I4, "compact", "deflate"),
    ("scalar_external", SCALAR, I4, "external", "deflate"),
    ("scalar_virtual", SCALAR, I4, "virtual", "deflate"),
    ("null", NULL, I4, "contiguous", "deflate"),
    ("vstr_compact", (4,), VSTR, "compact", "deflate"),
    ("vstr_external", (4,), VSTR, "external", "deflate"),
    ("vstr_chunked", (4,), VSTR, "chunked", "deflate"),
    ("empty", (4,), I4, "contiguous", None),
    ("empty_compact", (4,), I4, "compact", None),
]
LAYOUT_CLASS = {"compact": 0, "contiguous": 1, "external": 1, "chunked": 2, "virtual": 3}


def space(shape):
    return h5py.h5s.create_simple(shape) if isinstance(shape, tuple) else h5py.h5s.create(shape)


def dcpl(name, shape, storage, flt):
    p = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    if storage == "compact":
        p.set_layout(h5py.h5d.COMPACT)
    elif storage == "external":
        p.set_external(f"{name}.raw".encode(), 0, 4 if shape == SCALAR else 64)
    elif storage == "chunked":
        p.set_chunk((2,))
    elif storage == "virtual":
        p.set_virtual(space(shape), b".", b"src_s", space(shape))
    if flt == "deflate":
        p.set_deflate(6)
    elif flt == "shuffle":
        p.set_shuffle()
    elif flt == "fletcher32":
        p.set_fletcher32()
    return p


with h5py.File(NAME, "w") as f:
    f.create_dataset("src_s", data=7, dtype="<i4")
    for name, shape, dtype, storage, flt in DATASETS:
        h5py.h5d.create(f.id, name.encode(), dtype, space(shape),
                        dcpl=dcpl(name, shape, storage, flt))
        if flt is None:
            continue
        try:
            h5py.h5d.create(f.id, (name + "_mandatory").encode(), dtype, space(shape),
                            dcpl=dcpl(name, shape, storage, "fletcher32"))
        except Exception as e:
            assert "not suitable for filters" in str(e), (name, e)
        else:
            raise SystemExit(f"{name}: fletcher32 accepted")

buf = open(NAME, "rb").read()
with h5py.File(NAME, "r") as f:
    assert sorted(f) == sorted([d[0] for d in DATASETS] + ["src_s"]), list(f)
    for name, _, _, storage, _ in DATASETS:
        kinds = dict(messages(buf, h5py.h5o.get_info(f.id, name.encode()).addr))
        assert (0x0B in kinds) == (name == "vstr_chunked"), name
        assert kinds[0x08][1] == LAYOUT_CLASS[storage], name

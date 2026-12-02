#!/usr/bin/env python3
"""Generate the fixture of `tests/null_dataspace_layouts.rs`: a NULL dataspace
under each layout libhdf5 lets it take.

  null_dataspace_layouts.h5 : int32, H5S_NULL, never written:
      "contiguous"  the default layout
      "compact"     H5D_COMPACT, a 0-byte image
      "external"    null.raw, offset 0, 16 bytes
      "virtual"     All of "src_e" onto All of the NULL extent
      "src_e"       int32 [0] of max [unlimited], chunks of 1: the source
  A chunked layout is refused ("dimensionality of chunks doesn't match the
  dataspace"); each of the others reads back as an empty selection.

Regenerate with:  python3 gen_null_dataspace_layouts.py  (from this dir)
"""
import h5py

NAME = "null_dataspace_layouts.h5"


def null():
    return h5py.h5s.create(h5py.h5s.NULL)


def dcpl(layout):
    p = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    if layout == "compact":
        p.set_layout(h5py.h5d.COMPACT)
    elif layout == "external":
        p.set_external(b"null.raw", 0, 16)
    elif layout == "virtual":
        p.set_virtual(null(), b".", b"src_e", null())
    elif layout == "chunked":
        p.set_chunk((1,))
    return p


with h5py.File(NAME, "w") as f:
    f.create_dataset("src_e", shape=(0,), maxshape=(None,), dtype="<i4", chunks=(1,))
    for layout in ["contiguous", "compact", "external", "virtual"]:
        h5py.h5d.create(f.id, layout.encode(), h5py.h5t.STD_I32LE, null(), dcpl=dcpl(layout))
    try:
        h5py.h5d.create(f.id, b"chunked", h5py.h5t.STD_I32LE, null(), dcpl=dcpl("chunked"))
    except Exception as e:
        assert "dimensionality of chunks doesn't match the dataspace" in str(e), e
    else:
        raise SystemExit("a NULL dataspace took a chunked layout")

with h5py.File(NAME, "r") as f:
    assert sorted(f) == ["compact", "contiguous", "external", "src_e", "virtual"], list(f)
    for name in ["contiguous", "compact", "external", "virtual"]:
        d = f[name]
        assert d.id.get_space().get_simple_extent_type() == h5py.h5s.NULL, name
        assert isinstance(d[()], h5py.Empty), name

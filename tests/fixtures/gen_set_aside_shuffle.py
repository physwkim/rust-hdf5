#!/usr/bin/env python3
"""Generate the fixture of `tests/set_aside_shuffle.rs`: the shuffle filter of
a chunked dataset of a variable-length type, which libhdf5 1.14.6 and 2.0
set aside (`H5Z_ignore_filters`) and so never give the element size
`H5Z__set_local_shuffle` adds.

  set_aside_shuffle.h5 : [4], chunks of 2, H5Pset_shuffle:
      "vstr"          vlen str, "a", "bb", "ccc", "dddd"
      "vstr_deflate"  vlen str, then deflate 6, "a", "bb", "ccc", "dddd"
      "vbytes"        vlen of uint8, never written
      "i4"            int32 1, 2, 3, 4: the filter applies
  Only "i4" stores shuffle with a value, its element size (4,); the others
  store none, so the shuffle fails on each chunk and, being optional, is
  skipped with bit 0 of the chunk's filter mask set.

Regenerate with:  python3 gen_set_aside_shuffle.py  (from this dir)
"""
import h5py
import numpy as np

NAME = "set_aside_shuffle.h5"
VSTR = h5py.h5t.py_create(h5py.string_dtype(), logical=True)
VBYTES = h5py.h5t.py_create(h5py.vlen_dtype(np.uint8), logical=True)
STRINGS = np.array(["a", "bb", "ccc", "dddd"], dtype=object)
DATASETS = [  # name, type, deflate, data
    ("vstr", VSTR, False, STRINGS),
    ("vstr_deflate", VSTR, True, STRINGS),
    ("vbytes", VBYTES, False, None),
    ("i4", h5py.h5t.STD_I32LE, False, np.arange(1, 5, dtype="<i4")),
]

with h5py.File(NAME, "w") as f:
    for name, dtype, deflate, data in DATASETS:
        p = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        p.set_chunk((2,))
        p.set_shuffle()
        if deflate:
            p.set_deflate(6)
        h5py.h5d.create(f.id, name.encode(), dtype, h5py.h5s.create_simple((4,)), dcpl=p)
        if data is not None:
            f[name][...] = data

with h5py.File(NAME, "r") as f:
    for name, _, _, data in DATASETS:
        d = f[name]
        shuffle = d.id.get_create_plist().get_filter(0)
        assert shuffle[0] == h5py.h5z.FILTER_SHUFFLE, name
        assert shuffle[2] == ((4,) if name == "i4" else ()), (name, shuffle)
        masks = [d.id.get_chunk_info(i).filter_mask for i in range(d.id.get_num_chunks())]
        assert masks == ([] if data is None else [0 if name == "i4" else 1] * 2), (name, masks)

#!/usr/bin/env python3
"""Generate `dense_attrs_kept.h5`, used by `tests/write_session_reads.rs`.

Seven attributes in dense storage: libhdf5 moves to dense past eight and
returns to compact only below six, so deleting two of nine leaves a count
this crate's writer would lay out compactly.

    ~/micromamba/envs/tomo/bin/python tests/fixtures/gen_dense_attrs_kept.py
"""
import pathlib

import h5py
import numpy as np

path = pathlib.Path(__file__).resolve().parent / "dense_attrs_kept.h5"
with h5py.File(path, "w", libver=("v108", "v108")) as f:
    data = f.create_dataset("data", data=np.arange(4, dtype="<i4"))
    for i in range(9):
        data.attrs["a%d" % i] = np.int32(i)
    del data.attrs["a7"]
    del data.attrs["a8"]

with h5py.File(path) as f:
    data = f["data"]
    assert len(data.attrs) == 7
    assert h5py.h5o.get_info(data.id).meta_size.attr.index_size > 0
print("generated", path)

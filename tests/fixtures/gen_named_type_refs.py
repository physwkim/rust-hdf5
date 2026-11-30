#!/usr/bin/env python3
"""Generate `named_type_refs.h5`, used by `tests/write_session_reads.rs`.

Object references to a committed datatype, which this crate's writer cannot
create, so a reopened file is the only place it meets them.

    ~/micromamba/envs/tomo/bin/python tests/fixtures/gen_named_type_refs.py
"""
import pathlib

import h5py
import numpy as np

path = pathlib.Path(__file__).resolve().parent / "named_type_refs.h5"
with h5py.File(path, "w", libver=("v108", "v108")) as f:
    f["t"] = np.dtype("<i4")
    data = f.create_dataset("data", data=np.arange(4, dtype="<i4"))
    data.attrs["refs"] = np.array([f["t"].ref, data.ref, f.ref], dtype=h5py.ref_dtype)
    f.create_dataset("refs", data=np.array([f["t"].ref], dtype=h5py.ref_dtype))

with h5py.File(path) as f:
    assert f[f["data"].attrs["refs"][0]].name == "/t"
    assert f[f["refs"][0]].name == "/t"
print("generated", path)

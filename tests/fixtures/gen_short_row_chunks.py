#!/usr/bin/env python3
"""Generate the fixture of `short_rows_copy_in_as_few_runs_as_wide_rows` in
`src/io/hyperslab.rs`: chunked datasets whose innermost rows are short, each
beside a twin holding the same bytes in rows as wide as the short one's chunk
rows, so a chunk of either copies to and from a buffer as the same runs once
trailing dimensions whole in both join (H5Shyper.c:609-618 at eeba6ab8).

  short_row_chunks.h5 (made by libhdf5, no filter):
    rgb       u8 (128, 256, 3), chunks (64, 64, 3), element i holds i % 251
    rgb_twin  u8 (128, 768),    chunks (64, 192),  the same bytes
    xyz       f8 (4096, 3),     chunks (256, 3),   element i holds i
    xyz_twin  f8 (12288,),      chunks (768,),     the same bytes

Regenerate:  python3 gen_short_row_chunks.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py
import numpy as np

rgb = (np.arange(128 * 256 * 3) % 251).astype("u1")
xyz = np.arange(4096 * 3, dtype="<f8")
with h5py.File("short_row_chunks.h5", "w") as f:
    f.create_dataset("rgb", data=rgb.reshape(128, 256, 3), chunks=(64, 64, 3))
    f.create_dataset("rgb_twin", data=rgb.reshape(128, 768), chunks=(64, 192))
    f.create_dataset("xyz", data=xyz.reshape(4096, 3), chunks=(256, 3))
    f.create_dataset("xyz_twin", data=xyz, chunks=(768,))

with h5py.File("short_row_chunks.h5", "r") as f:
    for name in ["rgb", "rgb_twin", "xyz", "xyz_twin"]:
        ds = f[name]
        print(h5py.version.hdf5_version, name, ds.shape, ds.chunks, float(ds[()].sum()))

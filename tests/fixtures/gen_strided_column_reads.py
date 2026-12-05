#!/usr/bin/env python3
"""Generate the fixture of `a_column_reads_without_per_element_work` in
`src/io/reader.rs`: datasets whose selected columns are one element wide, so
every run of a column read is one element, which libhdf5 gathers out of whole
chunks and sieve windows (H5Dchunk.c:2891, H5Dcontig.c:1034 at eeba6ab8).

  strided_column_reads.h5 (made by libhdf5, no filter):
    xyz         f8 (6144, 3),     chunks (1024, 3),  element i holds i
    xyz_contig  f8 (6144, 3),     contiguous,        element i holds i
    rgb         u1 (128, 128, 3), chunks (64, 64, 3), element i holds i % 251

Regenerate:  python3 gen_strided_column_reads.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py
import numpy as np

xyz = np.arange(6144 * 3, dtype="<f8").reshape(6144, 3)
rgb = (np.arange(128 * 128 * 3) % 251).astype("u1").reshape(128, 128, 3)
with h5py.File("strided_column_reads.h5", "w") as f:
    f.create_dataset("xyz", data=xyz, chunks=(1024, 3))
    f.create_dataset("xyz_contig", data=xyz)
    f.create_dataset("rgb", data=rgb, chunks=(64, 64, 3))

with h5py.File("strided_column_reads.h5", "r") as f:
    for name in ["xyz", "xyz_contig", "rgb"]:
        ds = f[name]
        print(h5py.version.hdf5_version, name, ds.shape, ds.chunks, float(ds[..., 1].sum()))

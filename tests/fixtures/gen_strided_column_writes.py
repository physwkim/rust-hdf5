#!/usr/bin/env python3
"""Time libhdf5's column writes for `tests/strided_column_writes.rs`.

The test starts from `strided_column_reads.h5` (`gen_strided_column_reads.py`)
and makes no fixture of its own. This writes the same columns into a copy
of it with libhdf5, which moves them through its sieve buffer and chunk
cache (H5Dcontig.c:1293, H5Dchunk.c:3234 at eeba6ab8), and prints each
column write's best time against reading the whole dataset, putting the
column in and writing it all back, and the sums the test expects.

Run:  python3 gen_strided_column_writes.py  (from this dir)
Requires h5py (libhdf5); run it under each libhdf5 to compare.
"""
import os
import shutil
import tempfile
import time

import h5py
import numpy as np

column = -np.arange(6144, dtype="<f8")
channel = (np.arange(128 * 128) % 7).astype("u1").reshape(128, 128)


def best(f):
    out = float("inf")
    for _ in range(15):
        at = time.perf_counter()
        f()
        out = min(out, time.perf_counter() - at)
    return out


with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "strided_column_writes.h5")
    shutil.copy("strided_column_reads.h5", path)
    with h5py.File(path, "r+") as f:
        f.create_dataset("rgb_contig", data=f["rgb"][...])
        for name, sel, value in [
            ("xyz", np.s_[:, 1], column),
            ("xyz_contig", np.s_[:, 1], column),
            ("rgb", np.s_[:, :, 1], channel),
            ("rgb_contig", np.s_[:, :, 1], channel),
        ]:
            ds = f[name]

            def write_column():
                ds[sel] = value

            def patch_whole():
                whole = ds[...]
                whole[sel] = value
                ds[...] = whole

            c, w = best(write_column), best(patch_whole)
            print(
                f"{h5py.version.hdf5_version} {name:>10} column {c * 1e3:.3f} ms, "
                f"whole read, patch and write {w * 1e3:.3f} ms, ratio {c / w:.2f}"
            )
    with h5py.File(path, "r") as f:
        print(
            ";".join(
                f"{k}={float(f[k][...].sum())},{float(f[k][..., 1].sum())}"
                for k in sorted(f)
            )
        )

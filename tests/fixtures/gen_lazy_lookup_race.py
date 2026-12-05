#!/usr/bin/env python3
"""Generate the fixtures of `tests/lazy_lookup_race.rs`: a file whose
lookups, listings and name search a lazy reader loads only as they are
asked for, so threads racing from a fresh open load the same groups at once.

  lazy_lookup_race_{earliest,latest}.h5 : libver earliest (symbol tables)
  and latest (compact and dense links).
    "g1"          group, attribute NX_class, datasets d0..d4, "sub/deep/x".
    "dense"       group of 40 links: groups s00, s04, .. s36 each holding
                  "v" and "inner/w", datasets n01.. between them.
    "alias"       hard link to /g1, "dense/back" to /g1/sub (nlink 2).
    "soft"        soft link to /g1/sub, "dense/soft2" to /dense/s04/inner.
    "T"           committed type, also linked as "dense/T2".
    "g1/dlink"    dataset, also linked as "dense/dhard".
    "ext"         external link to lazy_lookup_race_ext.h5:/data.
    "refs"        object references to /g1/sub/deep/x, /alias, /dense/back,
                  /T, /dense/dhard and /dense/s08/inner: reading them names
                  each target by the search over the whole file.
  lazy_lookup_race_ext.h5 : "data", int32[10].

Regenerate with:  python3 gen_lazy_lookup_race.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py
import numpy as np

with h5py.File("lazy_lookup_race_ext.h5", "w") as f:
    f["data"] = np.arange(10, dtype="i4")
for libver in ["earliest", "latest"]:
    with h5py.File(f"lazy_lookup_race_{libver}.h5", "w", libver=libver) as f:
        g1 = f.create_group("g1")
        g1.attrs["NX_class"] = "NXentry"
        for i in range(5):
            g1[f"d{i}"] = np.full(8, i, dtype="i4")
        deep = g1.create_group("sub/deep")
        deep["x"] = np.arange(16, dtype="f8")
        g1["sub"].attrs["a"] = 7
        dense = f.create_group("dense")
        for i in range(40):
            if i % 4 == 0:
                sg = dense.create_group(f"s{i:02d}")
                sg["v"] = np.full(3, i, dtype="i2")
                sg.create_group("inner")["w"] = np.full(2, i, dtype="i8")
            else:
                dense[f"n{i:02d}"] = np.full(4, i, dtype="i4")
        f["alias"] = g1
        dense["back"] = g1["sub"]
        f["soft"] = h5py.SoftLink("/g1/sub")
        dense["soft2"] = h5py.SoftLink("/dense/s04/inner")
        f["T"] = np.dtype("<f4")
        dense["T2"] = f["T"]
        g1["dlink"] = np.arange(6, dtype="u1")
        dense["dhard"] = g1["dlink"]
        f["ext"] = h5py.ExternalLink("lazy_lookup_race_ext.h5", "/data")
        refs = f.create_dataset("refs", (6,), dtype=h5py.ref_dtype)
        refs[0] = f["g1/sub/deep/x"].ref
        refs[1] = f["alias"].ref
        refs[2] = f["dense/back"].ref
        refs[3] = f["T"].ref
        refs[4] = f["dense/dhard"].ref
        refs[5] = f["dense/s08/inner"].ref
